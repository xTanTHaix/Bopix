//! Exact bit-level pure-Rust conversions for IEEE binary16, `BFloat16`, and OCP FP8 (`E4M3FN`/`E5M2`).

// Every narrowing cast below is explicitly range-checked and masked by IEEE/OCP field widths.
#![allow(clippy::cast_possible_truncation)]

/// Computes the exact IEEE binary32 bit pattern for a binary16 input without loops.
const fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;

    if exp == 0 {
        if mant == 0 {
            return sign;
        }
        // Normalize subnormal binary16 into normal binary32 via a single lzcnt/bsr instruction.
        let m = mant as u32;
        // Bit 10 (0x0400) has 21 leading zeros in u32; shift places the leading 1 at bit 10.
        let shift = m.leading_zeros() - 21;
        let e = 113 - shift; // 127 - 15 + 1 - shift
        let f32_mant = ((m << shift) & 0x03FF) << 13;
        return sign | (e << 23) | f32_mant;
    }

    if exp == 0x1F {
        if mant == 0 {
            return sign | 0x7F80_0000;
        }
        return sign | 0x7FC0_0000 | ((mant as u32) << 13);
    }

    let f32_exp = (exp as u32) + 112; // 127 - 15
    sign | (f32_exp << 23) | ((mant as u32) << 13)
}

/// Converts an IEEE 754 binary16 bit pattern into an exact `f32`.
#[inline]
#[must_use]
pub const fn f16_to_f32(bits: u16) -> f32 {
    f32::from_bits(f16_to_f32_bits(bits))
}

/// Converts an `f32` into an IEEE 754 binary16 bit pattern using Round-to-Nearest-Even (RNE).
#[inline]
#[must_use]
pub const fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;

    // Preserve NaN as canonical quiet NaN without accidentally rounding into infinity.
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    // Exact RNE overflow threshold: midpoint between 65504.0 (0x7BFF, odd LSB) and 65536.0.
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    // Exact RNE underflow threshold: midpoint 2^-25 between 0.0 (even LSB) and 2^-24.
    if abs <= 0x3300_0000 {
        return sign;
    }

    if abs < 0x3880_0000 {
        // Subnormal binary16 region (2^-25 < |x| < 2^-14), branchless RNE carry-add.
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = 126 - (abs >> 23); // 14..=24
        let half = 1u32 << (shift - 1);
        let q = mant
            .wrapping_add(half - 1)
            .wrapping_add((mant >> shift) & 1)
            >> shift;
        return sign | (q as u16);
    }

    // Re-bias exponent and apply branchless RNE carry-add so mantissa overflow carries cleanly.
    let shifted = abs.wrapping_sub(112u32 << 23);
    let rounded = shifted.wrapping_add(0x0FFF + ((shifted >> 13) & 1));
    sign | ((rounded >> 13) as u16)
}

/// Converts a `BFloat16` bit pattern into an exact `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Copy, Clone)]
struct NarrowFloatSpec {
    mant_bits: u32,
    bias: i32,
    e_max: i32,
    /// `Some(max_finite)` for saturating formats without infinity (OCP `E4M3FN`).
    saturate_max: Option<u64>,
    inf_mag: u64,
    qnan_mag: u64,
    sign_shift: u32,
}

const F16_SPEC: NarrowFloatSpec = NarrowFloatSpec {
    mant_bits: 10,
    bias: 15,
    e_max: 15,
    saturate_max: None,
    inf_mag: 0x7C00,
    qnan_mag: 0x7E00,
    sign_shift: 15,
};

const BF16_SPEC: NarrowFloatSpec = NarrowFloatSpec {
    mant_bits: 7,
    bias: 127,
    e_max: 127,
    saturate_max: None,
    inf_mag: 0x7F80,
    qnan_mag: 0x7FC0,
    sign_shift: 15,
};

const FP8_E4M3FN_SPEC: NarrowFloatSpec = NarrowFloatSpec {
    mant_bits: 3,
    bias: 7,
    e_max: 8,
    saturate_max: Some(0x7E),
    inf_mag: 0x7E,
    qnan_mag: 0x7F,
    sign_shift: 7,
};

const FP8_E5M2_SPEC: NarrowFloatSpec = NarrowFloatSpec {
    mant_bits: 2,
    bias: 15,
    e_max: 15,
    saturate_max: None,
    inf_mag: 0x7C,
    qnan_mag: 0x7F,
    sign_shift: 7,
};

/// Single-step IEEE binary64 to narrow floating-point RNE encoder avoiding double rounding.
///
/// Casts between `i32` exponents and `u32`/`u64` shifts are bounded by the IEEE binary64 normal
/// range (`exp64 in 1..=2046`, `e in e_sub_min..=e_max`, `shift in 42..=52`).
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
const fn f64_to_narrow_bits(value: f64, spec: NarrowFloatSpec) -> u64 {
    let bits = value.to_bits();
    let sign = (bits >> 63) << spec.sign_shift;
    let exp64 = ((bits >> 52) & 0x7FF) as i32;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp64 == 0x7FF {
        if frac64 != 0 {
            return sign | spec.qnan_mag;
        }
        return match spec.saturate_max {
            Some(max_mag) => sign | max_mag,
            None => sign | spec.inf_mag,
        };
    }
    if exp64 == 0 {
        return sign;
    }

    let e = exp64 - 1023;
    let e_min = 1 - spec.bias;
    let e_sub_min = e_min - (spec.mant_bits as i32);

    if e > spec.e_max {
        return match spec.saturate_max {
            Some(max_mag) => sign | max_mag,
            None => sign | spec.inf_mag,
        };
    }
    if e < e_sub_min - 1 {
        return sign;
    }
    if e == e_sub_min - 1 {
        // Exact tie `2^(e_sub_min - 1)` rounds to zero; any nonzero tail rounds to min subnormal.
        return if frac64 != 0 { sign | 1 } else { sign };
    }

    if e < e_min {
        let m53 = frac64 | (1u64 << 52);
        let shift = (52 + e_sub_min - e) as u32;
        let round_bit = 1u64 << (shift - 1);
        let sticky = (m53 & (round_bit - 1)) != 0;
        let mut q = m53 >> shift;
        if (m53 & round_bit) != 0 && (sticky || (q & 1) != 0) {
            q += 1;
        }
        return sign | q;
    }

    let shift = 52 - spec.mant_bits;
    let t_exp = (e + spec.bias) as u64;
    let mut q = (t_exp << spec.mant_bits) | (frac64 >> shift);
    let round_bit = 1u64 << (shift - 1);
    let rem = frac64 & ((1u64 << shift) - 1);
    if rem > round_bit || (rem == round_bit && (q & 1) != 0) {
        q += 1;
    }
    if let Some(max_mag) = spec.saturate_max {
        // Clamp post-round carry so E4M3FN never spills from 0x7E (448.0) into NaN (0x7F).
        let clamped = if q > max_mag { max_mag } else { q };
        return sign | clamped;
    }
    sign | q
}

/// Converts an `f64` directly into an IEEE 754 binary16 bit pattern using single-step RNE.
#[inline]
#[must_use]
pub const fn f64_to_f16(value: f64) -> u16 {
    f64_to_narrow_bits(value, F16_SPEC) as u16
}

/// Converts an `f64` directly into `BFloat16` using single-step RNE with canonical quiet `NaN`.
#[inline]
#[must_use]
pub const fn f64_to_bf16(value: f64) -> u16 {
    f64_to_narrow_bits(value, BF16_SPEC) as u16
}

/// Converts an `f64` directly into OCP FP8 `E4M3FN` using saturating single-step RNE (`max = 448`).
#[inline]
#[must_use]
pub const fn f64_to_fp8_e4m3fn(value: f64) -> u8 {
    f64_to_narrow_bits(value, FP8_E4M3FN_SPEC) as u8
}

/// Converts an `f64` directly into OCP FP8 `E5M2` using single-step IEEE-aligned RNE.
#[inline]
#[must_use]
pub const fn f64_to_fp8_e5m2(value: f64) -> u8 {
    f64_to_narrow_bits(value, FP8_E5M2_SPEC) as u8
}

/// Converts an `f32` into `BFloat16` using Round-to-Nearest-Even with explicit NaN guarding.
#[inline]
#[must_use]
pub const fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    // Guard and canonicalize NaN: adding bias to 0x7FFF_FFFF would wrap into `-0.0` (`0x8000`).
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return sign | 0x7FC0;
    }
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Computes one OCP FP8 `E4M3FN` to binary32 bit-pattern table entry at compile time.
const fn compute_fp8_e4m3fn_entry(byte: u8) -> u32 {
    let sign = ((byte & 0x80) as u32) << 24;
    let mag = byte & 0x7F;
    if mag == 0 {
        return sign;
    }
    if mag == 0x7F {
        return sign | 0x7FC0_0000;
    }
    let exp = (mag >> 3) & 0x0F;
    let mant = mag & 0x07;
    if exp == 0 {
        // Subnormal E4M3FN: mant * 2^-9; shift places leading 1 at bit 3 (0x08).
        let m = mant as u32;
        let shift = m.leading_zeros() - 28;
        let e = 121 - shift; // 127 - 7 + 1 - shift
        return sign | (e << 23) | (((m << shift) & 0x07) << 20);
    }
    let f32_exp = (exp as u32) + 120; // 127 - 7
    sign | (f32_exp << 23) | ((mant as u32) << 20)
}

/// Static 1 KiB lookup table mapping every OCP FP8 `E4M3FN` byte to its exact `f32` bits.
const FP8_E4M3FN_TO_F32_LUT: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = compute_fp8_e4m3fn_entry(i as u8);
        i += 1;
    }
    table
};

/// Computes one OCP FP8 `E5M2` to binary32 bit-pattern table entry at compile time.
const fn compute_fp8_e5m2_entry(byte: u8) -> u32 {
    let sign = ((byte & 0x80) as u32) << 24;
    // Canonicalize all NaN encodings (0x7D..=0x7F, 0xFD..=0xFF) to quiet NaN matching f16/E4M3FN.
    if (byte & 0x7F) > 0x7C {
        return sign | 0x7FC0_0000;
    }
    // Non-NaN E5M2 shares the identical 1+5 exponent format with binary16 padded with 8 zero bits.
    f16_to_f32_bits((byte as u16) << 8)
}

/// Static 1 KiB lookup table mapping every OCP FP8 `E5M2` byte to its exact `f32` bits.
const FP8_E5M2_TO_F32_LUT: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = compute_fp8_e5m2_entry(i as u8);
        i += 1;
    }
    table
};

/// Converts an OCP FP8 `E4M3FN` byte (bias 7, max 448, no inf, NaN `0x7F`/`0xFF`) into `f32`.
#[inline]
#[must_use]
pub const fn fp8_e4m3fn_to_f32(byte: u8) -> f32 {
    f32::from_bits(FP8_E4M3FN_TO_F32_LUT[byte as usize])
}

/// Converts an `f32` into OCP FP8 `E4M3FN` using saturating RNE rounding (max finite `448.0`).
#[inline]
#[must_use]
pub const fn f32_to_fp8_e4m3fn(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;

    if abs > 0x7F80_0000 {
        return sign | 0x7F;
    }
    // Saturate overflow and +/-Inf to max finite 448.0 (0x7E = 0x43E0_0000).
    // Any value below 0x43E0_0000 rounds to at most 0x7E, never spilling into NaN (0x7F).
    if abs >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    // Exact RNE midpoint between 0 (even) and min subnormal 2^-9 (0x3B00_0000) is 2^-10 (0x3A80_0000).
    if abs <= 0x3A80_0000 {
        return sign;
    }
    if abs < 0x3C80_0000 {
        // Subnormal region (2^-10 < |x| < 2^-6), branchless RNE carry-add.
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        // At exp 118 (2^-9, min subnormal), shift is 23 placing bit 23 into bit 0 (`1`).
        let shift = 141 - (abs >> 23); // 21..=24
        let half = 1u32 << (shift - 1);
        let q = mant
            .wrapping_add(half - 1)
            .wrapping_add((mant >> shift) & 1)
            >> shift;
        return sign | (q as u8);
    }

    // Re-bias exponent and apply branchless RNE carry-add (guarded above against carry to 0x7F).
    let shifted = abs.wrapping_sub(120u32 << 23);
    let rounded = shifted.wrapping_add(0x0007_FFFF + ((shifted >> 20) & 1));
    sign | ((rounded >> 20) as u8)
}

/// Converts an OCP FP8 `E5M2` byte (bias 15, max 57344, inf `0x7C`/`0xFC`) into `f32`.
#[inline]
#[must_use]
pub const fn fp8_e5m2_to_f32(byte: u8) -> f32 {
    f32::from_bits(FP8_E5M2_TO_F32_LUT[byte as usize])
}

/// Converts an `f32` into OCP FP8 `E5M2` using IEEE-aligned RNE rounding.
#[inline]
#[must_use]
pub const fn f32_to_fp8_e5m2(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;

    if abs > 0x7F80_0000 {
        return sign | 0x7F;
    }
    // Midpoint between max finite 57344.0 (0x7B, odd LSB) and 65536.0 is 61440.0 (0x4770_0000).
    if abs >= 0x4770_0000 {
        return sign | 0x7C;
    }
    // Midpoint between 0.0 (even) and min subnormal 2^-16 (0x3780_0000) is 2^-17 (0x3700_0000).
    if abs <= 0x3700_0000 {
        return sign;
    }
    if abs < 0x3880_0000 {
        // Subnormal region (2^-17 < |x| < 2^-14), branchless RNE carry-add.
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = 134 - (abs >> 23); // 22..=24; at 2^-15 (exp=112), shift=22 -> bit 23 -> bit 1
        let half = 1u32 << (shift - 1);
        let q = mant
            .wrapping_add(half - 1)
            .wrapping_add((mant >> shift) & 1)
            >> shift;
        return sign | (q as u8);
    }

    // Re-bias exponent and apply branchless RNE carry-add.
    let shifted = abs.wrapping_sub(112u32 << 23);
    let rounded = shifted.wrapping_add(0x000F_FFFF + ((shifted >> 21) & 1));
    sign | ((rounded >> 21) as u8)
}
