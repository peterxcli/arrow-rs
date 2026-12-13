// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership

//! AVX-512 & BMI2 hardware-accelerated stream compaction kernels for `filter`.
//!
//! ### Key Microarchitectural Design (AMD Zen 4 / Intel Ice Lake+):
//! Memory-destination `VPCOMPRESS* [mem]{k1}, zmm` (`_mm512_mask_compressstoreu_epi*`)
//! is microcoded on AMD Zen 4 (~25-40 uops, ~60 cycles/store!).
//! Instead, our production kernels use **register-to-register** `_mm512_maskz_compress_epi*`
//! (pure hardware 2 uops, ~1-2 cycle throughput on Zen 4!) paired with **unmasked**
//! `_mm512_storeu_si512` overlapping stores into 64-byte padded output buffers.
//! We also retain `FilterSimdMode::Avx512MemCompress` (Round 1) for empirical microarchitectural
//! ablation against `FilterSimdMode::ForceAvx512` / `Adaptive` (Round 2/3).

use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(target_arch = "x86_64")]
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{ArrowNativeType, BooleanBuffer, Buffer};
#[cfg(target_arch = "x86_64")]
use arrow_buffer::{MutableBuffer, bit_util};
use arrow_schema::{DataType, Schema};

use crate::filter::FilterPredicate;
#[cfg(target_arch = "x86_64")]
use crate::filter::Packer;

/// Controls SIMD dispatch behavior for benchmarking and microarchitectural ablation studies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FilterSimdMode {
    /// Default (Round 3): Selectivity-adaptive dispatch using register-compress + overlapping
    /// unmasked 512-bit stores (`vpcompress* zmm, zmm` + `vmovdqu64 [mem], zmm`).
    Adaptive = 0,
    /// Baseline: Force upstream scalar/slice pathways.
    ForceScalar = 1,
    /// Round 2: Force register-compress + overlapping unmasked stores across all selectivities.
    ForceAvx512 = 2,
    /// Round 1 (Ablation): Memory-destination `_mm512_mask_compressstoreu_epi*` (`vpcompress* [mem], zmm`),
    /// demonstrating the AMD Zen 4 microcode trap (~60 cycles/store).
    Avx512MemCompress = 3,
}

static FILTER_SIMD_MODE: AtomicU8 = AtomicU8::new(FilterSimdMode::Adaptive as u8);

/// Sets the active [`FilterSimdMode`] globally (thread-safe, lock-free).
#[inline]
pub fn set_filter_simd_mode(mode: FilterSimdMode) {
    FILTER_SIMD_MODE.store(mode as u8, Ordering::Relaxed);
}

/// Returns the currently active [`FilterSimdMode`].
#[inline]
pub fn filter_simd_mode() -> FilterSimdMode {
    match FILTER_SIMD_MODE.load(Ordering::Relaxed) {
        1 => FilterSimdMode::ForceScalar,
        2 => FilterSimdMode::ForceAvx512,
        3 => FilterSimdMode::Avx512MemCompress,
        _ => FilterSimdMode::Adaptive,
    }
}

// Cached runtime CPU feature bitflags (bit 7 = initialized).
const CAPS_INIT: u8 = 0x80;
const CAP_AVX512_DW: u8 = 0x01; // avx512f + avx512vl + popcnt (4B & 8B)
const CAP_AVX512_VBMI2: u8 = 0x02; // + avx512bw + avx512vbmi2 (1B & 2B)
const CAP_AVX512_U128: u8 = 0x04; // avx512f + avx512vl + bmi2 + popcnt (16B)
const CAP_BMI2: u8 = 0x08; // bmi2 + popcnt (1-bit _pext_u64)

static CPU_CAPS: AtomicU8 = AtomicU8::new(0);

#[inline]
fn cpu_caps() -> u8 {
    let cached = CPU_CAPS.load(Ordering::Relaxed);
    if cached & CAPS_INIT != 0 {
        return cached;
    }
    detect_cpu_caps()
}

#[cold]
fn detect_cpu_caps() -> u8 {
    #[allow(unused_mut)]
    let mut caps = CAPS_INIT;
    #[cfg(target_arch = "x86_64")]
    {
        let has_popcnt = std::arch::is_x86_feature_detected!("popcnt");
        let has_bmi2 = std::arch::is_x86_feature_detected!("bmi2") && has_popcnt;
        let has_avx512_dw = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && has_popcnt;
        let has_vbmi2 = has_avx512_dw
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi2");

        if has_bmi2 {
            caps |= CAP_BMI2;
        }
        if has_avx512_dw {
            caps |= CAP_AVX512_DW;
        }
        if has_vbmi2 {
            caps |= CAP_AVX512_VBMI2;
        }
        if has_avx512_dw && has_bmi2 {
            caps |= CAP_AVX512_U128;
        }
    }
    CPU_CAPS.store(caps, Ordering::Relaxed);
    caps
}

/// Returns `true` if `data_type` is filtered via SIMD mask compaction without needing
/// materialized `Vec<usize>` indices from `FilterBuilder::optimize()`.
#[inline]
pub(crate) fn is_simd_compressible_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Boolean
        | DataType::Int8
        | DataType::UInt8
        | DataType::Int16
        | DataType::UInt16
        | DataType::Float16
        | DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(arrow_schema::IntervalUnit::YearMonth)
        | DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(arrow_schema::IntervalUnit::DayTime)
        | DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano)
        | DataType::Decimal128(_, _)
        | DataType::Utf8View
        | DataType::BinaryView => true,
        DataType::Dictionary(key_type, _) => is_simd_compressible_type(key_type),
        _ => false,
    }
}

/// Returns `true` when `FilterBuilder::optimize()` can be skipped for a multi-column
/// `RecordBatch` because all columns will use SIMD mask compaction directly.
#[inline]
pub(crate) fn should_skip_record_batch_optimize(
    schema: &Schema,
    filter_len: usize,
    true_count: usize,
) -> bool {
    if filter_len < 64 || true_count == 0 || true_count == filter_len {
        return false;
    }
    let mode = filter_simd_mode();
    if mode == FilterSimdMode::ForceScalar {
        return false;
    }
    let caps = cpu_caps();
    if caps & CAP_AVX512_DW == 0 {
        return false;
    }
    if mode == FilterSimdMode::Adaptive {
        if true_count * 32 < filter_len || true_count >= filter_len - filter_len / 64 {
            return false;
        }
    }
    schema
        .fields()
        .iter()
        .all(|f| is_simd_compressible_type(f.data_type()))
}

/// Decides whether `filter_native<T>` should dispatch to AVX-512 for `(elem_size, len, count)`.
#[inline]
fn should_dispatch_avx512(
    elem_size: usize,
    filter_len: usize,
    count: usize,
    has_precomputed_indices: bool,
    caps: u8,
    mode: FilterSimdMode,
) -> bool {
    if mode == FilterSimdMode::ForceScalar || filter_len == 0 || count == 0 || count == filter_len {
        return false;
    }

    let hw_ok = match elem_size {
        1 | 2 => caps & CAP_AVX512_VBMI2 != 0,
        4 | 8 => caps & CAP_AVX512_DW != 0,
        16 => caps & CAP_AVX512_U128 != 0,
        _ => false,
    };
    if !hw_ok {
        return false;
    }

    if mode == FilterSimdMode::ForceAvx512 || mode == FilterSimdMode::Avx512MemCompress {
        return true;
    }

    if filter_len < 64 {
        return false;
    }

    // Ultra-dense (> 98.4%): SlicesIterator copies multi-KB contiguous spans via `rep movsb`.
    if count >= filter_len - filter_len / 64 {
        return false;
    }

    // Ultra-sparse: avoid fetching cold cache lines when density is very small.
    let sparse_denom = match (elem_size, has_precomputed_indices) {
        (1 | 2, true) => 128,
        (1 | 2, false) => 256,
        (4, true) => 64,
        (4, false) => 128,
        (8, true) => 64,
        (8, false) => 64,
        (16, true) => 32,
        (16, false) => 64,
        _ => return false,
    };

    count * sparse_denom >= filter_len
}

/// Attempts to filter `values` using AVX-512 stream compaction.
#[inline]
pub(crate) fn try_filter_native_avx512<T: ArrowNativeType>(
    values: &[T],
    predicate: &FilterPredicate,
    has_precomputed_indices: bool,
) -> Option<Buffer> {
    let elem_size = std::mem::size_of::<T>();
    let filter_len = predicate.filter_len();
    let count = predicate.count();
    let mode = filter_simd_mode();
    let caps = cpu_caps();

    if !should_dispatch_avx512(
        elem_size,
        filter_len,
        count,
        has_precomputed_indices,
        caps,
        mode,
    ) {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        assert!(values.len() >= filter_len);
        let mask_chunks = predicate.filter_mask().bit_chunks();
        let out_bytes = count * elem_size;
        // Allocate +64 slack bytes so overlapping unmasked 512-bit stores (`vmovdqu64`)
        // never write past allocation bounds even on the final chunk.
        let mut out = MutableBuffer::with_capacity(out_bytes + 64);

        unsafe {
            if mode == FilterSimdMode::Avx512MemCompress {
                match elem_size {
                    1 => filter_u8_mem_compress(
                        values.as_ptr().cast(),
                        out.as_mut_ptr(),
                        &mask_chunks,
                    ),
                    2 => filter_u16_mem_compress(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    4 => filter_u32_mem_compress(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    8 => filter_u64_mem_compress(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    16 => filter_u128_mem_compress(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    _ => unreachable!(),
                }
            } else {
                match elem_size {
                    1 => {
                        filter_u8_reg_avx512(values.as_ptr().cast(), out.as_mut_ptr(), &mask_chunks)
                    }
                    2 => filter_u16_reg_avx512(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    4 => filter_u32_reg_avx512(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    8 => filter_u64_reg_avx512(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    16 => filter_u128_reg_avx512(
                        values.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        &mask_chunks,
                    ),
                    _ => unreachable!(),
                }
            }
            out.set_len(out_bytes);
        }
        Some(out.into())
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = values;
        None
    }
}

/// Appends filtered elements from `values` directly into `dst` using AVX-512 stream compaction
/// (used by `BatchCoalescer` in `DataFusion`'s `FilterExec`).
#[inline]
pub(crate) fn try_append_native_avx512<T: ArrowNativeType>(
    dst: &mut Vec<T>,
    values: &[T],
    predicate: &FilterPredicate,
    has_precomputed_indices: bool,
) -> bool {
    let elem_size = std::mem::size_of::<T>();
    let filter_len = predicate.filter_len();
    let count = predicate.count();
    let mode = filter_simd_mode();
    let caps = cpu_caps();

    if !should_dispatch_avx512(
        elem_size,
        filter_len,
        count,
        has_precomputed_indices,
        caps,
        mode,
    ) {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        assert!(values.len() >= filter_len);
        let cur_len = dst.len();
        // Reserve +64 bytes (`64 / elem_size` elements) of tail slack for overlapping 512-bit stores.
        let slack_elems = (64 / elem_size).max(4);
        dst.reserve(count + slack_elems);
        let mask_chunks = predicate.filter_mask().bit_chunks();

        unsafe {
            let out_ptr = dst.as_mut_ptr().add(cur_len);
            if mode == FilterSimdMode::Avx512MemCompress {
                match elem_size {
                    1 => {
                        filter_u8_mem_compress(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks)
                    }
                    2 => filter_u16_mem_compress(
                        values.as_ptr().cast(),
                        out_ptr.cast(),
                        &mask_chunks,
                    ),
                    4 => filter_u32_mem_compress(
                        values.as_ptr().cast(),
                        out_ptr.cast(),
                        &mask_chunks,
                    ),
                    8 => filter_u64_mem_compress(
                        values.as_ptr().cast(),
                        out_ptr.cast(),
                        &mask_chunks,
                    ),
                    16 => filter_u128_mem_compress(
                        values.as_ptr().cast(),
                        out_ptr.cast(),
                        &mask_chunks,
                    ),
                    _ => unreachable!(),
                }
            } else {
                match elem_size {
                    1 => filter_u8_reg_avx512(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks),
                    2 => {
                        filter_u16_reg_avx512(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks)
                    }
                    4 => {
                        filter_u32_reg_avx512(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks)
                    }
                    8 => {
                        filter_u64_reg_avx512(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks)
                    }
                    16 => {
                        filter_u128_reg_avx512(values.as_ptr().cast(), out_ptr.cast(), &mask_chunks)
                    }
                    _ => unreachable!(),
                }
            }
            dst.set_len(cur_len + count);
        }
        true
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, values);
        false
    }
}

/// Runtime-dispatched BMI2 `_pext_u64` bitmask compaction for `BooleanBuffer` and `NullBuffer`.
#[inline]
pub(crate) fn try_filter_bits_bmi2(
    buffer: &BooleanBuffer,
    predicate: &FilterPredicate,
) -> Option<Buffer> {
    if filter_simd_mode() == FilterSimdMode::ForceScalar {
        return None;
    }
    if cpu_caps() & CAP_BMI2 == 0 {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        Some(unsafe { filter_bits_compress_bmi2(buffer, predicate) })
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buffer, predicate);
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn append_remainder_scalar<T: Copy>(
    src_base: *const T,
    mut dst_ptr: *mut T,
    mut rem_mask: u64,
) {
    while rem_mask != 0 {
        let tz = rem_mask.trailing_zeros() as usize;
        unsafe {
            *dst_ptr = *src_base.add(tz);
            dst_ptr = dst_ptr.add(1);
        }
        rem_mask &= rem_mask - 1;
    }
}

// =========================================================================================
// PRODUCTION KERNELS (Round 2/3): Register-to-Register `vpcompress* zmm, zmm` + Unmasked
// Overlapping 512-bit Store (`vmovdqu64 [mem], zmm`) — 1-2 Cycle Hardware Fast Path on Zen 4
// =========================================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
unsafe fn filter_u8_reg_avx512(
    mut src_ptr: *const u8,
    mut dst_ptr: *mut u8,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_maskz_compress_epi8, _mm512_storeu_si512};

    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        unsafe {
            let v = _mm512_loadu_si512(src_ptr.cast());
            let c = _mm512_maskz_compress_epi8(mask, v);
            _mm512_storeu_si512(dst_ptr.cast(), c);
            dst_ptr = dst_ptr.add(mask.count_ones() as usize);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
unsafe fn filter_u16_reg_avx512(
    mut src_ptr: *const u16,
    mut dst_ptr: *mut u16,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_maskz_compress_epi16, _mm512_storeu_si512};

    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let m0 = mask as u32;
        let m1 = (mask >> 32) as u32;
        unsafe {
            let v0 = _mm512_loadu_si512(src_ptr.cast());
            let v1 = _mm512_loadu_si512(src_ptr.add(32).cast());
            let c0 = _mm512_maskz_compress_epi16(m0, v0);
            let c1 = _mm512_maskz_compress_epi16(m1, v1);
            _mm512_storeu_si512(dst_ptr.cast(), c0);
            dst_ptr = dst_ptr.add(m0.count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c1);
            dst_ptr = dst_ptr.add(m1.count_ones() as usize);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,popcnt")]
unsafe fn filter_u32_reg_avx512(
    mut src_ptr: *const u32,
    mut dst_ptr: *mut u32,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_maskz_compress_epi32, _mm512_storeu_si512};

    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let m0 = mask as u16;
        let m1 = (mask >> 16) as u16;
        let m2 = (mask >> 32) as u16;
        let m3 = (mask >> 48) as u16;

        unsafe {
            let v0 = _mm512_loadu_si512(src_ptr.cast());
            let v1 = _mm512_loadu_si512(src_ptr.add(16).cast());
            let v2 = _mm512_loadu_si512(src_ptr.add(32).cast());
            let v3 = _mm512_loadu_si512(src_ptr.add(48).cast());

            let c0 = _mm512_maskz_compress_epi32(m0, v0);
            let c1 = _mm512_maskz_compress_epi32(m1, v1);
            let c2 = _mm512_maskz_compress_epi32(m2, v2);
            let c3 = _mm512_maskz_compress_epi32(m3, v3);

            _mm512_storeu_si512(dst_ptr.cast(), c0);
            dst_ptr = dst_ptr.add(m0.count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c1);
            dst_ptr = dst_ptr.add(m1.count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c2);
            dst_ptr = dst_ptr.add(m2.count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c3);
            dst_ptr = dst_ptr.add(m3.count_ones() as usize);

            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,popcnt")]
unsafe fn filter_u64_reg_avx512(
    mut src_ptr: *const u64,
    mut dst_ptr: *mut u64,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_maskz_compress_epi64, _mm512_storeu_si512};

    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let b = mask.to_le_bytes();
        unsafe {
            let v0 = _mm512_loadu_si512(src_ptr.cast());
            let v1 = _mm512_loadu_si512(src_ptr.add(8).cast());
            let v2 = _mm512_loadu_si512(src_ptr.add(16).cast());
            let v3 = _mm512_loadu_si512(src_ptr.add(24).cast());

            let c0 = _mm512_maskz_compress_epi64(b[0], v0);
            let c1 = _mm512_maskz_compress_epi64(b[1], v1);
            let c2 = _mm512_maskz_compress_epi64(b[2], v2);
            let c3 = _mm512_maskz_compress_epi64(b[3], v3);

            _mm512_storeu_si512(dst_ptr.cast(), c0);
            dst_ptr = dst_ptr.add(b[0].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c1);
            dst_ptr = dst_ptr.add(b[1].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c2);
            dst_ptr = dst_ptr.add(b[2].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c3);
            dst_ptr = dst_ptr.add(b[3].count_ones() as usize);

            let v4 = _mm512_loadu_si512(src_ptr.add(32).cast());
            let v5 = _mm512_loadu_si512(src_ptr.add(40).cast());
            let v6 = _mm512_loadu_si512(src_ptr.add(48).cast());
            let v7 = _mm512_loadu_si512(src_ptr.add(56).cast());

            let c4 = _mm512_maskz_compress_epi64(b[4], v4);
            let c5 = _mm512_maskz_compress_epi64(b[5], v5);
            let c6 = _mm512_maskz_compress_epi64(b[6], v6);
            let c7 = _mm512_maskz_compress_epi64(b[7], v7);

            _mm512_storeu_si512(dst_ptr.cast(), c4);
            dst_ptr = dst_ptr.add(b[4].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c5);
            dst_ptr = dst_ptr.add(b[5].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c6);
            dst_ptr = dst_ptr.add(b[6].count_ones() as usize);
            _mm512_storeu_si512(dst_ptr.cast(), c7);
            dst_ptr = dst_ptr.add(b[7].count_ones() as usize);

            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,bmi2,popcnt")]
unsafe fn filter_u128_reg_avx512(
    mut src_ptr: *const u128,
    dst_ptr: *mut u128,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{
        _mm512_loadu_si512, _mm512_maskz_compress_epi64, _mm512_storeu_si512, _pdep_u64,
    };

    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    let mut dst_u64 = dst_ptr.cast::<u64>();

    #[inline(always)]
    unsafe fn compact_32_views_reg(
        src_u128: *const u128,
        mut dst_u64: *mut u64,
        mask32: u64,
    ) -> *mut u64 {
        if mask32 == 0 {
            return dst_u64;
        }
        let src_u64 = src_u128.cast::<u64>();
        let even = unsafe { _pdep_u64(mask32, EVEN_BITS) };
        let pairs = even | (even << 1);
        let b = pairs.to_le_bytes();

        unsafe {
            let v0 = _mm512_loadu_si512(src_u64.cast());
            let v1 = _mm512_loadu_si512(src_u64.add(8).cast());
            let v2 = _mm512_loadu_si512(src_u64.add(16).cast());
            let v3 = _mm512_loadu_si512(src_u64.add(24).cast());

            let c0 = _mm512_maskz_compress_epi64(b[0], v0);
            let c1 = _mm512_maskz_compress_epi64(b[1], v1);
            let c2 = _mm512_maskz_compress_epi64(b[2], v2);
            let c3 = _mm512_maskz_compress_epi64(b[3], v3);

            _mm512_storeu_si512(dst_u64.cast(), c0);
            dst_u64 = dst_u64.add(b[0].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c1);
            dst_u64 = dst_u64.add(b[1].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c2);
            dst_u64 = dst_u64.add(b[2].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c3);
            dst_u64 = dst_u64.add(b[3].count_ones() as usize);

            let v4 = _mm512_loadu_si512(src_u64.add(32).cast());
            let v5 = _mm512_loadu_si512(src_u64.add(40).cast());
            let v6 = _mm512_loadu_si512(src_u64.add(48).cast());
            let v7 = _mm512_loadu_si512(src_u64.add(56).cast());

            let c4 = _mm512_maskz_compress_epi64(b[4], v4);
            let c5 = _mm512_maskz_compress_epi64(b[5], v5);
            let c6 = _mm512_maskz_compress_epi64(b[6], v6);
            let c7 = _mm512_maskz_compress_epi64(b[7], v7);

            _mm512_storeu_si512(dst_u64.cast(), c4);
            dst_u64 = dst_u64.add(b[4].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c5);
            dst_u64 = dst_u64.add(b[5].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c6);
            dst_u64 = dst_u64.add(b[6].count_ones() as usize);
            _mm512_storeu_si512(dst_u64.cast(), c7);
            dst_u64 = dst_u64.add(b[7].count_ones() as usize);
        }
        dst_u64
    }

    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let lo32 = mask as u32 as u64;
        let hi32 = mask >> 32;
        unsafe {
            dst_u64 = compact_32_views_reg(src_ptr, dst_u64, lo32);
            dst_u64 = compact_32_views_reg(src_ptr.add(32), dst_u64, hi32);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe {
        append_remainder_scalar(
            src_ptr,
            dst_u64.cast::<u128>(),
            mask_chunks.remainder_bits(),
        )
    };
}

// =========================================================================================
// ROUND-1 ABLATION KERNELS: Memory-Destination `_mm512_mask_compressstoreu_epi*`
// Retained specifically to demonstrate AMD Zen 4's `VPCOMPRESS* [mem]` microcode bottleneck!
// =========================================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
unsafe fn filter_u8_mem_compress(
    mut src_ptr: *const u8,
    mut dst_ptr: *mut u8,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_mask_compressstoreu_epi8};
    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        unsafe {
            let v = _mm512_loadu_si512(src_ptr.cast());
            _mm512_mask_compressstoreu_epi8(dst_ptr.cast(), mask, v);
            dst_ptr = dst_ptr.add(mask.count_ones() as usize);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
unsafe fn filter_u16_mem_compress(
    mut src_ptr: *const u16,
    mut dst_ptr: *mut u16,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_mask_compressstoreu_epi16};
    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let m0 = mask as u32;
        let m1 = (mask >> 32) as u32;
        unsafe {
            let v0 = _mm512_loadu_si512(src_ptr.cast());
            let v1 = _mm512_loadu_si512(src_ptr.add(32).cast());
            _mm512_mask_compressstoreu_epi16(dst_ptr.cast(), m0, v0);
            dst_ptr = dst_ptr.add(m0.count_ones() as usize);
            _mm512_mask_compressstoreu_epi16(dst_ptr.cast(), m1, v1);
            dst_ptr = dst_ptr.add(m1.count_ones() as usize);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,popcnt")]
unsafe fn filter_u32_mem_compress(
    mut src_ptr: *const u32,
    mut dst_ptr: *mut u32,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_mask_compressstoreu_epi32};
    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let m0 = mask as u16;
        let m1 = (mask >> 16) as u16;
        let m2 = (mask >> 32) as u16;
        let m3 = (mask >> 48) as u16;
        unsafe {
            let v0 = _mm512_loadu_si512(src_ptr.cast());
            let v1 = _mm512_loadu_si512(src_ptr.add(16).cast());
            let v2 = _mm512_loadu_si512(src_ptr.add(32).cast());
            let v3 = _mm512_loadu_si512(src_ptr.add(48).cast());
            _mm512_mask_compressstoreu_epi32(dst_ptr.cast(), m0, v0);
            dst_ptr = dst_ptr.add(m0.count_ones() as usize);
            _mm512_mask_compressstoreu_epi32(dst_ptr.cast(), m1, v1);
            dst_ptr = dst_ptr.add(m1.count_ones() as usize);
            _mm512_mask_compressstoreu_epi32(dst_ptr.cast(), m2, v2);
            dst_ptr = dst_ptr.add(m2.count_ones() as usize);
            _mm512_mask_compressstoreu_epi32(dst_ptr.cast(), m3, v3);
            dst_ptr = dst_ptr.add(m3.count_ones() as usize);
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,popcnt")]
unsafe fn filter_u64_mem_compress(
    mut src_ptr: *const u64,
    mut dst_ptr: *mut u64,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_mask_compressstoreu_epi64};
    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        let b = mask.to_le_bytes();
        unsafe {
            for s in 0..8 {
                let v = _mm512_loadu_si512(src_ptr.add(s * 8).cast());
                _mm512_mask_compressstoreu_epi64(dst_ptr.cast(), b[s], v);
                dst_ptr = dst_ptr.add(b[s].count_ones() as usize);
            }
            src_ptr = src_ptr.add(64);
        }
    }
    unsafe { append_remainder_scalar(src_ptr, dst_ptr, mask_chunks.remainder_bits()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,bmi2,popcnt")]
unsafe fn filter_u128_mem_compress(
    mut src_ptr: *const u128,
    dst_ptr: *mut u128,
    mask_chunks: &BitChunks<'_>,
) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_mask_compressstoreu_epi64, _pdep_u64};
    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    let mut dst_u64 = dst_ptr.cast::<u64>();
    for mask in mask_chunks.iter() {
        if mask == 0 {
            src_ptr = unsafe { src_ptr.add(64) };
            continue;
        }
        for half in [mask as u32 as u64, mask >> 32] {
            if half != 0 {
                let even = _pdep_u64(half, EVEN_BITS);
                let b = (even | (even << 1)).to_le_bytes();
                let src_u64 = src_ptr.cast::<u64>();
                unsafe {
                    for s in 0..8 {
                        let v = _mm512_loadu_si512(src_u64.add(s * 8).cast());
                        _mm512_mask_compressstoreu_epi64(dst_u64.cast(), b[s], v);
                        dst_u64 = dst_u64.add(b[s].count_ones() as usize);
                    }
                }
            }
            src_ptr = unsafe { src_ptr.add(32) };
        }
    }
    unsafe {
        append_remainder_scalar(
            src_ptr,
            dst_u64.cast::<u128>(),
            mask_chunks.remainder_bits(),
        )
    };
}

/// Runtime-dispatched BMI2 `_pext_u64` bitmask compaction for `BooleanBuffer` and `NullBuffer`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,popcnt")]
unsafe fn filter_bits_compress_bmi2(buffer: &BooleanBuffer, predicate: &FilterPredicate) -> Buffer {
    use std::arch::x86_64::_pext_u64;

    assert!(buffer.len() >= predicate.filter_len());
    let mask_chunks = predicate.filter_mask().bit_chunks();
    let value_chunks = BitChunks::new(buffer.values(), buffer.offset(), predicate.filter_len());
    let count = predicate.count();

    let mut out: Vec<u64> = Vec::with_capacity(count / 64 + 1);
    let ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut packer = Packer::default();

    #[inline(always)]
    unsafe fn push_pext(packer: &mut Packer, values: u64, mask: u64) -> Option<u64> {
        let bits = unsafe { _pext_u64(values, mask) };
        packer.push_compressed(bits, mask.count_ones())
    }

    for (index, mask) in mask_chunks.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        if let Some(complete) = unsafe { push_pext(&mut packer, value_chunks.chunk(index), mask) } {
            unsafe { ptr.add(idx).write(complete) };
            idx += 1;
        }
    }

    let rem_mask = mask_chunks.remainder_bits();
    if rem_mask != 0 {
        if let Some(complete) =
            unsafe { push_pext(&mut packer, value_chunks.remainder_bits(), rem_mask) }
        {
            unsafe { ptr.add(idx).write(complete) };
            idx += 1;
        }
    }

    if let Some((pending, _)) = packer.finish() {
        unsafe { ptr.add(idx).write(pending) };
        idx += 1;
    }

    unsafe { out.set_len(idx) };
    let mut out = MutableBuffer::from(out);
    out.truncate(bit_util::ceil(count, 8));
    out.into()
}
