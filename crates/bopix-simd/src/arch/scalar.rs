//! Portable scalar reference kernels for every `arch` slice operation.
//!
//! This module is the semantic definition for all SIMD fast paths: the
//! elementwise operators follow IEEE 754-2019 (including signed zeros, NaN
//! propagation through the non-NaN operand for `min`/`max`, and correctly
//! rounded `sqrt`/`fma`), and [`sum_f32_canonical`] / [`sum_f64_canonical`]
//! implement the canonical 8-lane reduction tree that every SIMD tier must
//! reproduce bit-for-bit on finite inputs. Slice functions validate lengths
//! (`E0603`), accept empty slices, and never panic.
//!
//! Transcendental slice functions delegate element-wise to the accurate
//! scalar kernels in `crate::transcendental` (Cody-Waite plus 1216-bit
//! Payne-Hanek range reduction), which is also the fallback used by the
//! vectorized fast paths for out-of-domain lanes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use bopix_error::SimdError;

/// Canonical reduction leaf block size in elements (`16 * 8` lanes).
pub const BASE: usize = 128;

/// Canonical reduction lane count; element `i` accumulates into lane `i & 7`.
pub const CANON_LANES: usize = 8;

/// Validates that two input slices share the expected length.
fn check_binary(op: &'static str, lhs: usize, rhs: usize, dst: usize) -> Result<(), SimdError> {
    if rhs != lhs {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: lhs,
            actual: rhs,
        });
    }
    if dst != lhs {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: lhs,
            actual: dst,
        });
    }
    Ok(())
}

/// Validates that a unary destination matches the source length.
fn check_unary(op: &'static str, src: usize, dst: usize) -> Result<(), SimdError> {
    if dst != src {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: src,
            actual: dst,
        });
    }
    Ok(())
}

/// Validates that a ternary destination matches all operand lengths.
fn check_ternary(
    op: &'static str,
    first: usize,
    second: usize,
    third: usize,
    dst: usize,
) -> Result<(), SimdError> {
    check_binary(op, first, second, dst)?;
    if third != first {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: first,
            actual: third,
        });
    }
    Ok(())
}

/// IEEE `min` for `f32`: a NaN operand yields the other operand, and
/// `min(-0.0, +0.0)` is `-0.0`.
#[inline]
#[must_use]
pub(crate) fn min_f32_elem(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        return a;
    }
    if b < a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    a
}

/// IEEE `max` for `f32`: a NaN operand yields the other operand, and
/// `max(-0.0, +0.0)` is `+0.0`.
#[inline]
#[must_use]
pub(crate) fn max_f32_elem(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a > b {
        return a;
    }
    if b > a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    a
}

/// IEEE `min` for `f64`: a NaN operand yields the other operand, and
/// `min(-0.0, +0.0)` is `-0.0`.
#[inline]
#[must_use]
pub(crate) fn min_f64_elem(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        return a;
    }
    if b < a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    a
}

/// IEEE `max` for `f64`: a NaN operand yields the other operand, and
/// `max(-0.0, +0.0)` is `+0.0`.
#[inline]
#[must_use]
pub(crate) fn max_f64_elem(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a > b {
        return a;
    }
    if b > a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    a
}

/// Bit-exact absolute value for `f32` (clears only the sign bit, so NaN
/// payloads are preserved).
#[inline]
#[must_use]
pub(crate) const fn abs_f32_elem(a: f32) -> f32 {
    f32::from_bits(a.to_bits() & 0x7fff_ffff)
}

/// Bit-exact negation for `f32` (flips only the sign bit).
#[inline]
#[must_use]
pub(crate) const fn neg_f32_elem(a: f32) -> f32 {
    f32::from_bits(a.to_bits() ^ 0x8000_0000)
}

/// Bit-exact absolute value for `f64` (clears only the sign bit).
#[inline]
#[must_use]
pub(crate) const fn abs_f64_elem(a: f64) -> f64 {
    f64::from_bits(a.to_bits() & 0x7fff_ffff_ffff_ffff)
}

/// Bit-exact negation for `f64` (flips only the sign bit).
#[inline]
#[must_use]
pub(crate) const fn neg_f64_elem(a: f64) -> f64 {
    f64::from_bits(a.to_bits() ^ 0x8000_0000_0000_0000)
}

/// Adds two `f32` slices elementwise into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("add_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a + b;
    }
    Ok(())
}

/// Subtracts two `f32` slices elementwise into `dst` (`lhs - rhs`).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("sub_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a - b;
    }
    Ok(())
}

/// Multiplies two `f32` slices elementwise into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("mul_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a * b;
    }
    Ok(())
}

/// Divides two `f32` slices elementwise into `dst` (`lhs / rhs`, IEEE 754).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("div_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a / b;
    }
    Ok(())
}

/// Takes the elementwise IEEE minimum of two `f32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("min_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = min_f32_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise IEEE maximum of two `f32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("max_f32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = max_f32_elem(a, b);
    }
    Ok(())
}

/// Left-shifted exact integer accumulator helpers for the software FMA.
///
/// The exact product `ma * mb` needs at most 106 bits and the addend at
/// most 53, so aligning both into a 256-bit magnitude with a sticky bit
/// for the discarded fraction is exact enough to round correctly in all
/// cases (including subnormal results), unlike a platform `mul_add`
/// libcall without hardware FMA.
const FMA_OFF: i32 = 140;

/// Places `mant` shifted left/right by `sh` bits into a 4-limb accumulator,
/// reporting whether any magnitude bits were discarded (sticky).
fn fma_shifted(mant: u128, sh: i32) -> ([u64; 4], bool) {
    let mut out = [0u64; 4];
    let mut discarded = false;
    if sh >= 0 {
        let s = sh as usize;
        let w = s / 64;
        let b = (s % 64) as u32;
        let lo = mant as u64;
        let hi = (mant >> 64) as u64;
        if w < 4 {
            out[w] = if b == 0 { lo } else { lo << b };
        }
        if b != 0 && w + 1 < 4 {
            out[w + 1] |= lo >> (64 - b);
        }
        if w + 1 < 4 {
            out[w + 1] |= if b == 0 { hi } else { hi << b };
        }
        if w + 2 < 4 && b != 0 {
            out[w + 2] |= hi >> (64 - b);
        }
    } else {
        let s = (-sh) as usize;
        if s >= 128 {
            discarded = mant != 0;
        } else {
            let v = mant >> s;
            out[0] = v as u64;
            out[1] = (v >> 64) as u64;
            if s > 0 {
                discarded = (mant & ((1u128 << s) - 1)) != 0;
            }
        }
    }
    (out, discarded)
}

/// Adds two 4-limb magnitudes (carry out is dropped; the FMA alignment
/// keeps sums below 2^248 so this cannot overflow in practice).
fn fma_add_mag(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = t as u64;
        carry = t >> 64;
    }
    out
}

/// Subtracts `b` from `a` (requires `a >= b` by construction).
fn fma_sub_mag(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = false;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
        out[i] = d2;
        borrow = b1 || b2;
    }
    out
}

/// Index of the most significant set bit, or `-1` for zero.
fn fma_msb(a: &[u64; 4]) -> i32 {
    let mut i = 3usize;
    loop {
        if a[i] != 0 {
            return (i as i32) * 64 + (63 - a[i].leading_zeros() as i32);
        }
        if i == 0 {
            return -1;
        }
        i -= 1;
    }
}

/// Extracts bits `[drop, drop + 64)` of the accumulator as a `u64`.
fn fma_shr_u64(a: &[u64; 4], drop: i32) -> u64 {
    if drop >= 256 {
        return 0;
    }
    let d = drop as usize;
    let w = d / 64;
    let b = (d % 64) as u32;
    let lo = if w < 4 { a[w] >> b } else { 0 };
    let hi = if b != 0 && w + 1 < 4 {
        a[w + 1] << (64 - b)
    } else {
        0
    };
    lo | hi
}

/// Returns `true` when any accumulator bit below position `k` is set.
fn fma_any_below(a: &[u64; 4], k: i32) -> bool {
    if k <= 0 {
        return false;
    }
    if k >= 256 {
        return a.iter().any(|&x| x != 0);
    }
    let kk = k as usize;
    let full = kk / 64;
    for limb in a.iter().take(full) {
        if *limb != 0 {
            return true;
        }
    }
    let b = (kk % 64) as u32;
    if b != 0 && full < 4 {
        let mask = (1u64 << b) - 1;
        return (a[full] & mask) != 0;
    }
    false
}

/// Exact software fused multiply-add core returning raw IEEE bits.
///
/// `value = (-1)^sign_a * mant_a * 2^exp_a`, etc. `p` is the significand
/// precision (24 or 53), `bias`/`emin`/`emax` the format geometry.
#[allow(clippy::too_many_arguments)]
fn fma_soft(
    sign_a: bool,
    exp_a: i32,
    mant_a: u128,
    sign_b: bool,
    exp_b: i32,
    mant_b: u128,
    sign_c: bool,
    exp_c: i32,
    mant_c: u128,
    p: i32,
    bias: i32,
    emin: i32,
    emax: i32,
    sign_bit: u64,
) -> u64 {
    let sign_p = sign_a ^ sign_b;
    let prod = mant_a * mant_b;
    let exp_p = exp_a + exp_b;
    // A zero addend acts as an exact zero at the product exponent.
    let (sign_c, exp_c, mant_c) = if mant_c == 0 {
        (sign_p, exp_p, 0u128)
    } else {
        (sign_c, exp_c, mant_c)
    };
    // The larger-magnitude term anchors the accumulator; compare by MSB
    // exponent first (the product mantissa spans up to 106 bits above its
    // LSB exponent), then by aligned mantissa on ties.
    let msb_exp = |mant: u128, exp: i32| -> i32 {
        if mant == 0 {
            i32::MIN / 2
        } else {
            exp + (127 - mant.leading_zeros() as i32)
        }
    };
    let vp = msb_exp(prod, exp_p);
    let vc = msb_exp(mant_c, exp_c);
    let prod_is_big = vp > vc
        || (vp == vc && {
            // Equal MSB exponents: LSB exponent gaps are bounded by the
            // mantissa bit-length difference (< 128), so u128 alignment is safe.
            // Align both mantissas to the smaller LSB exponent before comparing.
            let gap = exp_p - exp_c;
            if gap >= 0 {
                (prod << (gap as u32)) >= mant_c
            } else {
                prod >= (mant_c << ((-gap) as u32))
            }
        });
    let (big_mant, big_exp, big_sign, small_mant, small_exp) = if prod_is_big {
        (prod, exp_p, sign_p, mant_c, exp_c)
    } else {
        (mant_c, exp_c, sign_c, prod, exp_p)
    };
    let (big_acc, _) = fma_shifted(big_mant, FMA_OFF);
    let (small_acc, discarded) = fma_shifted(small_mant, FMA_OFF - (big_exp - small_exp));
    let one = [1u64, 0, 0, 0];
    let (acc, sticky, result_sign) = if sign_p == sign_c {
        (fma_add_mag(&big_acc, &small_acc), discarded, sign_p)
    } else if discarded {
        // True magnitude is `big - small - fraction`, `0 < fraction < 1`:
        // represent it as `(big - small - 1) + delta` with `0 < delta < 1`.
        let reduced = fma_sub_mag(&fma_sub_mag(&big_acc, &small_acc), &one);
        (reduced, true, big_sign)
    } else {
        (fma_sub_mag(&big_acc, &small_acc), false, big_sign)
    };
    let zero_sign = sign_p == sign_c && sign_p;
    let h = fma_msb(&acc);
    if h < 0 {
        return if zero_sign { sign_bit } else { 0 };
    }
    let mut e = h + big_exp - FMA_OFF;
    let keep: i32 = if e >= emin { p } else { p - (emin - e) };
    let drop = (h + 1) - keep;
    let (mut kept, guard, sticky_bits) = if drop <= 0 {
        // `drop <= 0` implies the MSB index `h < 53`, so `acc` fits in limb 0.
        let shifted = (u128::from(acc[0]) << ((-drop) as u32)) as u64;
        (shifted, false, false)
    } else {
        let guard = drop - 1 < 256 && fma_shr_u64(&acc, drop - 1) & 1 == 1;
        let sticky_bits = fma_any_below(&acc, drop - 1);
        (fma_shr_u64(&acc, drop), guard, sticky_bits)
    };
    let round_up = guard && (sticky || sticky_bits || (kept & 1) == 1);
    if round_up {
        kept += 1;
        if e >= emin && kept == (1u64 << p) {
            kept >>= 1;
            e += 1;
        }
    }
    if e < emin && kept == (1u64 << (p - 1)) {
        e = emin;
    }
    let sign_field = if result_sign { sign_bit } else { 0 };
    if e > emax {
        let exp_field = ((emax + bias + 1) as u64) << (p - 1);
        return sign_field | exp_field;
    }
    if e >= emin {
        let exp_field = ((e + bias) as u64) << (p - 1);
        let frac = kept - (1u64 << (p - 1));
        sign_field | exp_field | frac
    } else {
        sign_field | kept
    }
}

/// Decomposes a finite `f32` into `(sign, exp, mant)` with
/// `value = (-1)^sign * mant * 2^exp`.
fn parts_f32(x: f32) -> (bool, i32, u128) {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000 != 0;
    let field = ((bits >> 23) & 0xff) as i32;
    let frac = u128::from(bits & 0x007f_ffff);
    if field == 0 {
        (sign, -149, frac)
    } else {
        (sign, field - 127 - 23, frac | (1u128 << 23))
    }
}

/// Decomposes a finite `f64` into `(sign, exp, mant)`.
fn parts_f64(x: f64) -> (bool, i32, u128) {
    let bits = x.to_bits();
    let sign = bits & (1u64 << 63) != 0;
    let field = ((bits >> 52) & 0x7ff) as i32;
    let frac = u128::from(bits & ((1u64 << 52) - 1));
    if field == 0 {
        (sign, -1074, frac)
    } else {
        (sign, field - 1023 - 52, frac | (1u128 << 52))
    }
}

/// Correctly rounded fused multiply-add `a * b + c` for `f32` (exact
/// software kernel; bit-identical to hardware FMA on every tier).
#[inline]
#[must_use]
pub(crate) fn fma_f32_elem(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f32::NAN;
    }
    let sign_a = parts_f32(a).0;
    let sign_b = parts_f32(b).0;
    let sign_c = parts_f32(c).0;
    let sign_p = sign_a ^ sign_b;
    if (a.is_infinite() && b == 0.0) || (b.is_infinite() && a == 0.0) {
        return f32::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        if c.is_infinite() && sign_c != sign_p {
            return f32::NAN;
        }
        return if sign_p {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if c.is_infinite() {
        return c;
    }
    let (sa, ea, ma) = parts_f32(a);
    let (sb, eb, mb) = parts_f32(b);
    let (sc, ec, mc) = parts_f32(c);
    if ma == 0 || mb == 0 {
        if mc == 0 {
            let zero_sign = sign_p == sc && sign_p;
            return f32::from_bits(if zero_sign { 0x8000_0000 } else { 0 });
        }
        return c;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        f32::from_bits(fma_soft(
            sa,
            ea,
            ma,
            sb,
            eb,
            mb,
            sc,
            ec,
            mc,
            24,
            127,
            -126,
            127,
            1u64 << 31,
        ) as u32)
    }
}

/// Correctly rounded fused multiply-add `a * b + c` for `f64` (exact
/// software kernel; bit-identical to hardware FMA on every tier).
#[inline]
#[must_use]
pub(crate) fn fma_f64_elem(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN;
    }
    let sign_a = parts_f64(a).0;
    let sign_b = parts_f64(b).0;
    let sign_c = parts_f64(c).0;
    let sign_p = sign_a ^ sign_b;
    if (a.is_infinite() && b == 0.0) || (b.is_infinite() && a == 0.0) {
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        if c.is_infinite() && sign_c != sign_p {
            return f64::NAN;
        }
        return if sign_p {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if c.is_infinite() {
        return c;
    }
    let (sa, ea, ma) = parts_f64(a);
    let (sb, eb, mb) = parts_f64(b);
    let (sc, ec, mc) = parts_f64(c);
    if ma == 0 || mb == 0 {
        if mc == 0 {
            let zero_sign = sign_p == sc && sign_p;
            return f64::from_bits(if zero_sign { 1u64 << 63 } else { 0 });
        }
        return c;
    }
    f64::from_bits(fma_soft(
        sa,
        ea,
        ma,
        sb,
        eb,
        mb,
        sc,
        ec,
        mc,
        53,
        1023,
        -1022,
        1023,
        1u64 << 63,
    ))
}

/// Computes the fused multiply-add `a * b + c` for `f32` slices with a
/// single rounding (matches hardware FMA bit-for-bit).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f32_slice(
    lhs: &[f32],
    rhs: &[f32],
    addend: &[f32],
    dst: &mut [f32],
) -> Result<(), SimdError> {
    check_ternary("fma_f32", lhs.len(), rhs.len(), addend.len(), dst.len())?;
    for (((out, &a), &b), &c) in dst
        .iter_mut()
        .zip(lhs.iter())
        .zip(rhs.iter())
        .zip(addend.iter())
    {
        *out = fma_f32_elem(a, b, c);
    }
    Ok(())
}

/// Adds two `f64` slices elementwise into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("add_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a + b;
    }
    Ok(())
}

/// Subtracts two `f64` slices elementwise into `dst` (`lhs - rhs`).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("sub_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a - b;
    }
    Ok(())
}

/// Multiplies two `f64` slices elementwise into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("mul_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a * b;
    }
    Ok(())
}

/// Divides two `f64` slices elementwise into `dst` (`lhs / rhs`, IEEE 754).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("div_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a / b;
    }
    Ok(())
}

/// Takes the elementwise IEEE minimum of two `f64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("min_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = min_f64_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise IEEE maximum of two `f64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("max_f64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = max_f64_elem(a, b);
    }
    Ok(())
}

/// Computes the fused multiply-add `a * b + c` for `f64` slices with a
/// single rounding (matches hardware FMA bit-for-bit).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f64_slice(
    lhs: &[f64],
    rhs: &[f64],
    addend: &[f64],
    dst: &mut [f64],
) -> Result<(), SimdError> {
    check_ternary("fma_f64", lhs.len(), rhs.len(), addend.len(), dst.len())?;
    for (((out, &a), &b), &c) in dst
        .iter_mut()
        .zip(lhs.iter())
        .zip(rhs.iter())
        .zip(addend.iter())
    {
        *out = fma_f64_elem(a, b, c);
    }
    Ok(())
}

/// Computes the bit-exact absolute value of an `f32` slice into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn abs_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("abs_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = abs_f32_elem(a);
    }
    Ok(())
}

/// Computes the bit-exact negation of an `f32` slice into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn neg_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("neg_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = neg_f32_elem(a);
    }
    Ok(())
}

/// Computes the correctly rounded square root of an `f32` slice into `dst`
/// via the exact integer kernel in `crate::transcendental`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("sqrt_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::sqrt_f32(a);
    }
    Ok(())
}

/// Computes the bit-exact absolute value of an `f64` slice into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn abs_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("abs_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = abs_f64_elem(a);
    }
    Ok(())
}

/// Computes the bit-exact negation of an `f64` slice into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn neg_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("neg_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = neg_f64_elem(a);
    }
    Ok(())
}

/// Computes the correctly rounded square root of an `f64` slice into `dst`
/// via the exact integer kernel in `crate::transcendental`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("sqrt_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::sqrt_f64(a);
    }
    Ok(())
}

/// Applies the wrapping `i32` division `a / b`, yielding `0` when `b == 0`
/// (matching the `bopix-iter` scalar reference guard).
#[inline]
#[must_use]
pub(crate) const fn div_i32_elem(a: i32, b: i32) -> i32 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

/// Applies the wrapping `i64` division `a / b`, yielding `0` when `b == 0`.
#[inline]
#[must_use]
pub(crate) const fn div_i64_elem(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

/// Applies the wrapping `u32` division `a / b`, yielding `0` when `b == 0`.
#[inline]
#[must_use]
pub(crate) const fn div_u32_elem(a: u32, b: u32) -> u32 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

/// Applies the wrapping `u64` division `a / b`, yielding `0` when `b == 0`.
#[inline]
#[must_use]
pub(crate) const fn div_u64_elem(a: u64, b: u64) -> u64 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

/// Adds two `i32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("add_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_add(b);
    }
    Ok(())
}

/// Subtracts two `i32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("sub_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_sub(b);
    }
    Ok(())
}

/// Multiplies two `i32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("mul_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_mul(b);
    }
    Ok(())
}

/// Divides two `i32` slices elementwise into `dst`; a zero divisor yields
/// `0` (no trap), matching the scalar reference guard.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("div_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = div_i32_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise minimum of two `i32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("min_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a < b { a } else { b };
    }
    Ok(())
}

/// Takes the elementwise maximum of two `i32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("max_i32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a > b { a } else { b };
    }
    Ok(())
}

/// Adds two `i64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("add_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_add(b);
    }
    Ok(())
}

/// Subtracts two `i64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("sub_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_sub(b);
    }
    Ok(())
}

/// Multiplies two `i64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("mul_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_mul(b);
    }
    Ok(())
}

/// Divides two `i64` slices elementwise into `dst`; a zero divisor yields
/// `0` (no trap), matching the scalar reference guard.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("div_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = div_i64_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise minimum of two `i64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("min_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a < b { a } else { b };
    }
    Ok(())
}

/// Takes the elementwise maximum of two `i64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("max_i64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a > b { a } else { b };
    }
    Ok(())
}

/// Adds two `u32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("add_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_add(b);
    }
    Ok(())
}

/// Subtracts two `u32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("sub_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_sub(b);
    }
    Ok(())
}

/// Multiplies two `u32` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("mul_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_mul(b);
    }
    Ok(())
}

/// Divides two `u32` slices elementwise into `dst`; a zero divisor yields
/// `0` (no trap), matching the scalar reference guard.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("div_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = div_u32_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise minimum of two `u32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("min_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a < b { a } else { b };
    }
    Ok(())
}

/// Takes the elementwise maximum of two `u32` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("max_u32", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a > b { a } else { b };
    }
    Ok(())
}

/// Adds two `u64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("add_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_add(b);
    }
    Ok(())
}

/// Subtracts two `u64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("sub_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_sub(b);
    }
    Ok(())
}

/// Multiplies two `u64` slices elementwise (wrapping) into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("mul_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = a.wrapping_mul(b);
    }
    Ok(())
}

/// Divides two `u64` slices elementwise into `dst`; a zero divisor yields
/// `0` (no trap), matching the scalar reference guard.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("div_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = div_u64_elem(a, b);
    }
    Ok(())
}

/// Takes the elementwise minimum of two `u64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("min_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a < b { a } else { b };
    }
    Ok(())
}

/// Takes the elementwise maximum of two `u64` slices into `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("max_u64", lhs.len(), rhs.len(), dst.len())?;
    for ((out, &a), &b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = if a > b { a } else { b };
    }
    Ok(())
}

/// Computes `exp` for an `f32` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn exp_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("exp_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::exp_f32(a);
    }
    Ok(())
}

/// Computes `exp` for an `f64` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn exp_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("exp_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::exp_f64(a);
    }
    Ok(())
}

/// Computes `sin` for an `f32` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sin_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("sin_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::sin_f32(a);
    }
    Ok(())
}

/// Computes `sin` for an `f64` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sin_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("sin_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::sin_f64(a);
    }
    Ok(())
}

/// Computes `cos` for an `f32` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn cos_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("cos_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::cos_f32(a);
    }
    Ok(())
}

/// Computes `cos` for an `f64` slice via the accurate scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn cos_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("cos_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::cos_f64(a);
    }
    Ok(())
}

/// Computes the natural logarithm for an `f32` slice via the accurate
/// scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn log_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("log_f32", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::log_f32(a);
    }
    Ok(())
}

/// Computes the natural logarithm for an `f64` slice via the accurate
/// scalar kernel.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn log_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("log_f64", src.len(), dst.len())?;
    for (out, &a) in dst.iter_mut().zip(src.iter()) {
        *out = crate::transcendental::log_f64(a);
    }
    Ok(())
}

/// Canonical 8-lane block sum for `f32` over at most [`BASE`] elements:
/// eight accumulators seeded with `0.0`, element `i` added into lane
/// `i & 7` sequentially, merged with the fixed tree
/// `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))`.
#[must_use]
pub(crate) fn sum_f32_block(src: &[f32]) -> f32 {
    let mut acc = [0.0f32; CANON_LANES];
    for (i, &x) in src.iter().enumerate() {
        acc[i & 7] += x;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}

/// Canonical 8-lane block sum for `f64`; see the `f32` block kernel in this module.
#[must_use]
pub(crate) fn sum_f64_block(src: &[f64]) -> f64 {
    let mut acc = [0.0f64; CANON_LANES];
    for (i, &x) in src.iter().enumerate() {
        acc[i & 7] += x;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}

/// Canonical deterministic sum of an `f32` slice.
///
/// Slices of at most [`BASE`] elements use `sum_f32_block`; longer slices
/// split at `len / 2` and add the two recursive halves, so every tier
/// (scalar, SSE4.2, AVX2, AVX-512, NEON, Wasm128) produces bit-identical
/// results for finite inputs. An empty slice sums to `0.0`.
#[must_use]
pub fn sum_f32_canonical(src: &[f32]) -> f32 {
    if src.len() <= BASE {
        return sum_f32_block(src);
    }
    let mid = src.len() / 2;
    sum_f32_canonical(&src[..mid]) + sum_f32_canonical(&src[mid..])
}

/// Canonical deterministic sum of an `f64` slice; see [`sum_f32_canonical`].
#[must_use]
pub fn sum_f64_canonical(src: &[f64]) -> f64 {
    if src.len() <= BASE {
        return sum_f64_block(src);
    }
    let mid = src.len() / 2;
    sum_f64_canonical(&src[..mid]) + sum_f64_canonical(&src[mid..])
}
