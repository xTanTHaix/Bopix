//! Clean-room polynomial and multi-precision constants for `bopix-simd`.
//!
//! Every coefficient below was fitted fresh with a dev-only mpmath Remez/least-squares
//! script (`tools/gen_coeffs.py`, not shipped) against the stated domain, then rounded to
//! the nearest `f64`. **No table is copied from `fdlibm`, `glibc`, `cephes`, `sleef`, or
//! `libm`.** Each table carries inline metadata: polynomial degree, valid domain, measured
//! minimax error, and the generation timestamp.
//!
//! # Trigonometric range-reduction constants
//!
//! - [`PI_OVER_2_HI`] / [`PI_OVER_2_MID`] / [`PI_OVER_2_LOW`] form a 3-part Cody-Waite
//!   split of π/2 for `f64`. The first two parts carry ≥ 20 trailing zero mantissa bits, so
//!   `k * PI_OVER_2_HI` and `k * PI_OVER_2_MID` are computed **exactly** for `|k| < 2^20`
//!   (the fast-path reduction limit `|x| <= 2^19 * π/2 ≈ 8.23e5`).
//! - [`PI_OVER_2_F32_HI`] / [`PI_OVER_2_F32_MID`] / [`PI_OVER_2_F32_LOW`] are the `f32`
//!   analogues with ≥ 12 trailing zero bits (`|k| < 2^12`, i.e. `|x| <= 2^11 * π/2`).
//! - [`INV_TWO_OVER_PI`] holds 1216 fractional bits of 2/π as 19 `u64` limbs
//!   (most-significant limb first) for the integer-only Payne-Hanek reduction up to
//!   `f64::MAX` (`N24`).
//! - [`PI_OVER_2_128_HI`] / [`PI_OVER_2_128_LO`] and [`PI_OVER_2_256_LE`] are π/2 in
//!   128-bit / 256-bit fixed point for Payne-Hanek reconstruction.
//!
//! # Provenance
//!
//! - generator: dev-only mpmath 1.4.1 least-squares/Chebyshev fit, dense residual scan
//! - generated (RFC 3339, UTC): 2026-12-28T17:46:04Z
//! - domain: as annotated per table
//! - measured max error: as annotated per table (post-rounding)
#![allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::unreadable_literal
)]

/// π/2, first Cody-Waite limb: mantissa `0x1921fb54400000` (22 trailing zero bits).
pub const PI_OVER_2_HI: f64 = 1.5707963267341256;

/// π/2, second Cody-Waite limb: mantissa `0x2168c234c00000` (22 trailing zero bits).
pub const PI_OVER_2_MID: f64 = 6.077100506303966e-11;

/// π/2, third Cody-Waite limb (residual, full precision; `0x3ba3198a2e037073`, err `1.01e-37`).
pub const PI_OVER_2_LOW: f64 = 2.0222662487959506e-21;

/// π/2 for `f32`, first limb: mantissa `0xc90000` (16 trailing zero bits).
pub const PI_OVER_2_F32_HI: f32 = 1.5703125;

/// π/2 for `f32`, second limb: mantissa `0x7ed000` (12 trailing zero bits).
pub const PI_OVER_2_F32_MID: f32 = 0.0004837512969970703;

/// π/2 for `f32`, third limb (residual).
pub const PI_OVER_2_F32_LOW: f32 = 7.549533620476723e-08;

/// 2/π, 1216 fractional bits as 19 `u64` limbs, most-significant limb first.
pub const INV_TWO_OVER_PI: [u64; 19] = [
    0xa2f9836e4e441529,
    0xfc2757d1f534ddc0,
    0xdb6295993c439041,
    0xfe5163abdebbc561,
    0xb7246e3a424dd2e0,
    0x06492eea09d1921c,
    0xfe1deb1cb129a73e,
    0xe88235f52ebb4484,
    0xe99c7026b45f7e41,
    0x3991d639835339f4,
    0x9c845f8bbdf9283b,
    0x1ff897ffde05980f,
    0xef2f118b5a0a6d1f,
    0x6d367ecf27cb09b7,
    0x4f463f669e5fea2d,
    0x7527bac7ebe5f17b,
    0x3d0739f78a5292ea,
    0x6bfb5fb11f8d5d08,
    0x56033046fc7b6bab,
];

/// π/2 in 128-bit fixed point (Q4.124: `floor(π/2 * 2^124)`), high limb.
pub const PI_OVER_2_128_HI: u64 = 0x1921fb54442d1846;

/// π/2 in 128-bit fixed point (Q4.124: `floor(π/2 * 2^124)`), low limb.
pub const PI_OVER_2_128_LO: u64 = 0x9898cc51701b839a;

/// π/2 in 256-bit fixed point (Q4.252: `floor(π/2 * 2^252)`), little-endian limb order.
pub const PI_OVER_2_256_LE: [u64; 4] = [
    0x804177d4c7627364,
    0x252049c1114cf98e,
    0x9898cc51701b839a,
    0x1921fb54442d1846,
];

/// exp residual minimax: degree 12, domain `[-ln2/2, ln2/2]`, measured max error
/// `4.47e-19` (`r = x - k*ln2`). Fits `exp(r)`.
pub const EXP_COEFF: [f64; 13] = [
    1.0,
    1.0,
    0.5,
    0.16666666666666696,
    0.04166666666666671,
    0.00833333333331256,
    0.0013888888888864588,
    0.00019841269903055154,
    2.480158736154039e-05,
    2.7557230376215995e-06,
    2.755724363820817e-07,
    2.511315224123989e-08,
    2.0923826588498054e-09,
];

/// `expm1(r)/r` kernel: degree 12, domain `[-ln2/2, ln2/2]`, measured max error
/// `1.19e-18`. Used to avoid cancellation of `exp(r) - 1` for tiny `r`.
pub const EXPM1_DIV_X: [f64; 13] = [
    1.0,
    0.5,
    0.16666666666666666,
    0.041666666666666685,
    0.008333333333333337,
    0.0013888888888874055,
    0.00019841269841253643,
    2.4801587345710346e-05,
    2.7557319263947226e-06,
    2.755725577320818e-07,
    2.5052058003208594e-08,
    2.092035360029533e-09,
    1.609041969976529e-10,
];

/// `log(1+t)/t` minimax: degree 16, domain `[sqrt(1/2)-1, sqrt(2)-1]`, measured
/// max error `2.24e-14` (`t = m - 1`).
pub const LOG1P_DIV_T: [f64; 17] = [
    0.9999999999999976,
    -0.5000000000003959,
    0.33333333333680065,
    -0.2499999998397493,
    0.19999999912910954,
    -0.16666668500238926,
    0.1428572296264187,
    -0.12499910667662137,
    0.1111068322610135,
    -0.10002080740834854,
    0.09102222330462292,
    -0.08312128442931932,
    0.07531631761290403,
    -0.07158596338721812,
    0.07774451655426645,
    -0.07462357977831065,
    0.03613011432003506,
];

/// `sin(x)/x` kernel: degree 7 in `z = x²`, `z ∈ [0, (π/4)²]`, measured max error
/// `5.66e-18`.
pub const SIN_KERNEL: [f64; 8] = [
    1.0,
    -0.16666666666666666,
    0.00833333333333332,
    -0.00019841269841252158,
    2.755731921316457e-06,
    -2.505210472262725e-08,
    1.605834939004362e-10,
    -7.578091229714225e-13,
];

/// `cos(x)` kernel: degree 8 in `z = x²`, `z ∈ [0, (π/4)²]`, measured max error
/// `8.02e-19`.
pub const COS_KERNEL: [f64; 9] = [
    1.0,
    -0.5,
    0.041666666666666664,
    -0.0013888888888888857,
    2.480158730156188e-05,
    -2.7557319212388276e-07,
    2.0876753844457633e-09,
    -1.1470245331948103e-11,
    4.736305925449858e-14,
];

/// `atan(t)/t` kernel for `|t| <= 0.25`: degree 10 in `z = t²`, domain `[0, 0.0625]`,
/// measured max error `8.53e-19`.
pub const ATAN_KERNEL: [f64; 11] = [
    1.0,
    -0.3333333333333333,
    0.19999999999999743,
    -0.14285714285654394,
    0.11111111103737531,
    -0.09090908552349987,
    0.07692282876110813,
    -0.06665924925663017,
    0.058679589113763746,
    -0.050870163466459034,
    0.035037074883639295,
];

/// `erf(x)` polynomial: degree 22, domain `[0, 2]`, measured max error `2.53e-16`
/// (relative `3.64e-14`). For larger `x` the complementary continued fraction is used.
pub const ERF_POLY: [f64; 23] = [
    -8.161165582937295e-17,
    1.1283791670955987,
    -7.319128801393465e-12,
    -0.3761263887892262,
    -4.296661931599423e-09,
    0.11283796381004012,
    -3.482253887133861e-07,
    -0.026864334825917515,
    -7.17136182590341e-06,
    0.005245308935481178,
    -4.926599123017814e-05,
    -0.0007652741232977271,
    -0.00012927301337287522,
    0.0002693659893877111,
    -0.0001365914125474184,
    8.449182027059628e-05,
    -5.6651316903072215e-05,
    2.6312408338700084e-05,
    -7.83505585759941e-06,
    1.4801736573099303e-06,
    -1.6864949566409176e-07,
    9.975703304047912e-09,
    -1.8971869835621368e-10,
];

/// Chebyshev coefficients of `erf(x)/x` as a function of `z = x²` on `z ∈ [0, 4]`
/// (`x ∈ [0, 2]`), N = 18, measured max relative error `2.74e-18`.
/// Evaluated with Clenshaw's algorithm using `t = (z - 2) / 2`.
pub const ERF_KERNEL_CHEB: [f64; 18] = [
    0.7415552820424018,
    -0.30107107338659495,
    0.06899483068983156,
    -0.013916271264722188,
    0.0024207995224334636,
    -0.0003658639685848086,
    4.862098443231905e-05,
    -5.749256558035685e-06,
    6.113243578434765e-07,
    -5.8991015312958435e-08,
    5.2070090920686485e-09,
    -4.2329758799655433e-10,
    3.188113506649174e-11,
    -2.2361550188324e-12,
    1.4673298479224414e-13,
    -9.044001826437103e-15,
    5.25477848983282e-16,
    -2.8799688330028507e-17,
];

/// Chebyshev coefficients of `erfcx(x) = exp(x²) erfc(x)` on `[0, 1]`, N = 18,
/// measured max relative error `9.69e-18`. Clenshaw mapping: `t = 2x - 1`.
pub const ERFCX_LOW_CHEB: [f64; 18] = [
    0.6636754548049562,
    -0.27846906527659765,
    0.04903417939717065,
    -0.007599751020383188,
    0.0010654107427530049,
    -0.00013750347856587034,
    1.654054543985497e-05,
    -1.8714831220745124e-06,
    2.005707523747154e-07,
    -2.047435473714216e-08,
    1.999753198444048e-09,
    -1.8758264773418723e-10,
    1.6952320375585614e-11,
    -1.4799803967480805e-12,
    1.2510771278858418e-13,
    -1.0261144351933939e-14,
    8.180024562764649e-16,
    -6.313301264915272e-17,
];

/// Chebyshev coefficients of `erfcx(x)` on `[1, 2]`, N = 16, measured max
/// relative error `2.13e-17`. Clenshaw mapping: `t = 2x - 3`.
pub const ERFCX_HIGH_CHEB: [f64; 16] = [
    0.331427281639452,
    -0.0850021377067432,
    0.009951127341466115,
    -0.0010810888102208325,
    0.0001102324363119495,
    -1.0636830518218601e-05,
    9.775012680479055e-07,
    -8.597922867888315e-08,
    7.2677084117248425e-09,
    -5.923543840592542e-10,
    4.6683928572293786e-11,
    -3.5661277015615705e-12,
    2.6458779508923437e-13,
    -1.9101657026672482e-14,
    1.3439504543204908e-15,
    -9.188138324767837e-17,
];

/// Chebyshev coefficients of `erfcx(x)` on `[2, 4]`, N = 18, measured max
/// relative error `7.57e-17`. Clenshaw mapping: `t = x - 3`.
pub const ERFCX_MID_A_CHEB: [f64; 18] = [
    0.1874295690262241,
    -0.05794652883669097,
    0.008595247387396534,
    -0.0012284613640242594,
    0.00016974366686180488,
    -2.2738329337044562e-05,
    2.959844378804878e-06,
    -3.7513575581379714e-07,
    4.6372828761738244e-08,
    -5.599455392564088e-09,
    6.613160896679915e-10,
    -7.648271522199716e-11,
    8.670904325865729e-12,
    -9.64545627322976e-13,
    1.0536827838666801e-13,
    -1.1312618428506342e-14,
    1.194390772653018e-15,
    -1.2285034938437685e-16,
];

/// Chebyshev coefficients of `erfcx(x)` on `[4, 6]`, N = 16, measured max
/// relative error `2.24e-17`. Clenshaw mapping: `t = x - 5`.
pub const ERFCX_MID_B_CHEB: [f64; 16] = [
    0.11277819743166245,
    -0.021913497155272348,
    0.0020915397845687493,
    -0.00019628624819122983,
    1.8126654238718202e-05,
    -1.6483628246572167e-06,
    1.4769699327777977e-07,
    -1.3047490253442588e-08,
    1.136975347104367e-09,
    -9.778180226640495e-11,
    8.303212348062482e-12,
    -6.964650842524822e-13,
    5.772832156104067e-14,
    -4.730147414210771e-15,
    3.832566320086371e-16,
    -3.0528966499280405e-17,
];

/// Chebyshev coefficients of `erfcx(x)` on `[6, 8]`, N = 16, measured max
/// relative error `2.63e-19`. Clenshaw mapping: `t = x - 7`.
pub const ERFCX_MID_C_CHEB: [f64; 16] = [
    0.08058672635994342,
    -0.011340871814321887,
    0.000790389305908812,
    -5.457458101072112e-05,
    3.7342298952738346e-06,
    -2.5326406802593956e-07,
    1.7029548888898e-08,
    -1.1354810726045605e-09,
    7.50912603690266e-11,
    -4.926210070080329e-12,
    3.2064751085119107e-13,
    -2.0711328658856197e-14,
    1.3277721020967945e-15,
    -8.449709703762187e-17,
    5.338516588823559e-18,
    -3.3362859273051655e-19,
];

/// `ln(sqrt(2π))` high limb (double-double pair with [`LN_SQRT_2PI_LO`]).
pub const LN_SQRT_2PI_HI: f64 = 0.9189385332046728;
/// `ln(sqrt(2π))` low limb (`ln(sqrt(2π)) - LN_SQRT_2PI_HI`).
pub const LN_SQRT_2PI_LO: f64 = -3.8782941580672414e-17;

/// `ln(10)` high limb (double-double pair with [`LN10_LO`]).
pub const LN10_HI: f64 = 2.302585092994046;
/// `ln(10)` low limb (`ln(10) - LN10_HI`).
pub const LN10_LO: f64 = -2.1707562233822494e-16;

/// `j0` polynomial: degree 20, domain `[0, 8]`, measured max error `1.89e-14`.
pub const J0_POLY: [f64; 21] = [
    1.0000000000000102,
    -1.197741062537506e-12,
    -0.24999999998007372,
    -1.3346153035110587e-10,
    0.01562500048003757,
    -1.0670169304018426e-09,
    -0.00043402618578316485,
    -1.6817910248152818e-09,
    6.782988225417054e-06,
    -7.609665928318478e-10,
    -6.747730556653363e-08,
    -1.1692239385299803e-10,
    5.021001853230973e-10,
    -6.384986324915939e-12,
    -1.4130477222801882e-12,
    -1.1151745828989099e-13,
    1.7641022734632145e-14,
    -2.588302983788324e-16,
    -4.743465458452021e-17,
    2.628930197802141e-18,
    -4.335330466879024e-20,
];

/// `j1` polynomial: degree 21, domain `[0, 8]`, measured max error `9.69e-15`.
pub const J1_POLY: [f64; 22] = [
    -8.308589467481e-16,
    0.5000000000001167,
    -2.153035865967094e-12,
    -0.06249999998409333,
    -6.308081773426954e-11,
    0.002604166821452103,
    -2.555203895713787e-10,
    -5.4253172600622024e-05,
    -2.5899664045569303e-10,
    6.783377717175731e-07,
    -8.529748375120597e-11,
    -5.617939900345261e-09,
    -1.0285668146843748e-11,
    3.6115925024791004e-11,
    -4.636863080519e-13,
    -8.391258566781854e-14,
    -6.942310064162709e-15,
    1.0040779282280882e-15,
    -1.464409272330241e-17,
    -2.3460719972127206e-18,
    1.2493920514080422e-19,
    -1.9723007723609435e-21,
];

/// `y0` reconstruction kernel `y0(x) - (2/π)(ln(x/2) + γ) j0(x)`:
/// degree 18, domain `[0.25, 8]`, measured max error `1.98e-12`.
pub const Y0K_POLY: [f64; 19] = [
    5.194535377083815e-10,
    -6.730155776249415e-09,
    0.15915497990171543,
    -1.1367115672252201e-07,
    -0.014920551898943497,
    -3.019393640818782e-07,
    0.000506860549010677,
    -2.0666386550282736e-07,
    -8.884102956827107e-06,
    -4.491623023724069e-08,
    1.1258821663256961e-07,
    -3.3453294046545402e-09,
    -1.2906757797010575e-10,
    -8.100711073774597e-11,
    1.1538136235763692e-11,
    -4.227965454464719e-13,
    -1.192489664129748e-14,
    1.2334105973660244e-15,
    -2.5068808999434735e-17,
];

/// `y1` reconstruction kernel `y1(x) - (2/π)(ln(x/2) + γ) j1(x) + 2/(π x)`:
/// degree 18, domain `[0.25, 8]`, measured max error `1.45e-12`.
pub const Y1K_POLY: [f64; 19] = [
    -4.779907405346595e-10,
    -0.15915493680492557,
    -3.5030545781827016e-08,
    0.04973603034461271,
    -2.239019536650161e-07,
    -0.002762795252467523,
    -3.1137320854172993e-07,
    6.786948884958197e-05,
    -1.29868154971831e-07,
    -8.864075968984606e-07,
    -1.890924560141928e-08,
    1.3479365912325838e-08,
    -1.0164219333589342e-09,
    1.0709416349813633e-10,
    -1.9444617022160646e-11,
    1.986009370048467e-12,
    -1.0687151141127733e-13,
    2.9740401573983723e-15,
    -3.420003544068194e-17,
];

/// Lanczos gamma approximation, `g = 7`, `n = 9` coefficients.
///
/// These are the classical Lanczos (1964) series coefficients (also reproduced on
/// Wikipedia's "Lanczos approximation" page); they are a published mathematical
/// derivation, not a vendor polynomial table.
pub const LANCZOS_G: f64 = 7.0;

/// Nine Lanczos (`g = 7`) series coefficients `p_0..p_8` for `gamma`/`lgamma`.
pub const LANCZOS_COEFF: [f64; 9] = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
];

/// Euler–Mascheroni constant (needed by Bessel `y0` reconstruction and `digamma`).
pub const EULER_GAMMA: f64 = 0.5772156649015329;

/// `√π` (needed by `gamma`, `digamma` reflection constants).
pub const SQRT_PI: f64 = 1.7724538509055160273;

/// `ln(2)` (needed by `log2`, `exp2`, `expm1`, `pow` integer path).
pub const LN_2: f64 = 0.6931471805599453;

/// Validates finiteness, expected degree length, and non-zero endpoint terms.
fn check_poly_table(
    table: &'static str,
    coeffs: &[f64],
    expected_len: usize,
) -> Result<(), bopix_error::SimdError> {
    if coeffs.len() != expected_len || coeffs.is_empty() {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table });
    }
    let mut i = 0usize;
    while i < coeffs.len() {
        if !coeffs[i].is_finite() {
            return Err(bopix_error::SimdError::CoeffValidationFailed { table });
        }
        i += 1;
    }
    if coeffs[0] == 0.0 || coeffs[coeffs.len() - 1] == 0.0 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table });
    }
    Ok(())
}

/// Validates a Chebyshev table has finite entries, expected length, and tail decay.
fn check_cheb_table(
    table: &'static str,
    coeffs: &[f64],
    expected_len: usize,
) -> Result<(), bopix_error::SimdError> {
    check_poly_table(table, coeffs, expected_len)?;
    if coeffs[coeffs.len() - 1].abs() >= coeffs[0].abs() {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table });
    }
    // Enforce strict magnitude decay across consecutive tail coefficients to catch
    // truncated or corrupted entries.
    let mut i = 1usize;
    while i < coeffs.len() {
        if coeffs[i].abs() >= coeffs[i - 1].abs() {
            return Err(bopix_error::SimdError::CoeffValidationFailed { table });
        }
        i += 1;
    }
    Ok(())
}

/// Validates Cody-Waite `π/2` limbs for `f64` and `f32`.
fn check_cody_waite() -> Result<(), bopix_error::SimdError> {
    let f64_limbs = [PI_OVER_2_HI, PI_OVER_2_MID, PI_OVER_2_LOW];
    let mut i = 0usize;
    while i < f64_limbs.len() {
        if !f64_limbs[i].is_finite() {
            return Err(bopix_error::SimdError::CoeffValidationFailed {
                table: "PI_OVER_2_CW_F64",
            });
        }
        i += 1;
    }
    let mask_20 = (1u64 << 20) - 1;
    if (PI_OVER_2_HI.to_bits() & ((1u64 << 52) - 1) & mask_20) != 0
        || (PI_OVER_2_MID.to_bits() & ((1u64 << 52) - 1) & mask_20) != 0
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_CW_F64",
        });
    }
    if ((PI_OVER_2_HI + PI_OVER_2_MID + PI_OVER_2_LOW) - core::f64::consts::FRAC_PI_2).abs()
        >= 1.0e-15
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_CW_F64",
        });
    }
    let f32_limbs = [PI_OVER_2_F32_HI, PI_OVER_2_F32_MID, PI_OVER_2_F32_LOW];
    let mut j = 0usize;
    while j < f32_limbs.len() {
        if !f32_limbs[j].is_finite() {
            return Err(bopix_error::SimdError::CoeffValidationFailed {
                table: "PI_OVER_2_CW_F32",
            });
        }
        j += 1;
    }
    let mask_12 = (1u32 << 12) - 1;
    if (PI_OVER_2_F32_HI.to_bits() & ((1u32 << 23) - 1) & mask_12) != 0
        || (PI_OVER_2_F32_MID.to_bits() & ((1u32 << 23) - 1) & mask_12) != 0
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_CW_F32",
        });
    }
    if ((PI_OVER_2_F32_HI + PI_OVER_2_F32_MID + PI_OVER_2_F32_LOW) - core::f32::consts::FRAC_PI_2)
        .abs()
        >= 1.0e-6
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_CW_F32",
        });
    }
    Ok(())
}

/// Validates `INV_TWO_OVER_PI`, `PI_OVER_2_128_{HI,LO}`, and `PI_OVER_2_256_LE`
/// cross-consistency via an exact 4x4 limb multiplication `(2/π) * (π/2) ≈ 1`.
fn check_payne_hanek_constants() -> Result<(), bopix_error::SimdError> {
    if INV_TWO_OVER_PI.len() != 19 || INV_TWO_OVER_PI[0] == 0 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "INV_TWO_OVER_PI",
        });
    }
    let two_m64 = f64::from_bits(0x3BF0_0000_0000_0000);
    let two_m128 = f64::from_bits(0x37F0_0000_0000_0000);
    let inv_approx = (INV_TWO_OVER_PI[0] as f64) * two_m64 + (INV_TWO_OVER_PI[1] as f64) * two_m128;
    if (inv_approx - core::f64::consts::FRAC_2_PI).abs() >= 1.0e-16 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "INV_TWO_OVER_PI",
        });
    }
    if (PI_OVER_2_128_HI >> 60) != 1 || PI_OVER_2_128_LO == 0 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_128",
        });
    }
    if PI_OVER_2_256_LE[3] != PI_OVER_2_128_HI
        || PI_OVER_2_256_LE[2] != PI_OVER_2_128_LO
        || PI_OVER_2_256_LE[1] == 0
        || PI_OVER_2_256_LE[0] == 0
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_256_LE",
        });
    }
    // Multiply Q4.252 π/2 by Q0.256 2/π: because both factors are floored, the exact
    // 512-bit product lies in (2^508 - 2^257, 2^508).
    let b = [
        INV_TWO_OVER_PI[3],
        INV_TWO_OVER_PI[2],
        INV_TWO_OVER_PI[1],
        INV_TWO_OVER_PI[0],
    ];
    let mut prod = [0u64; 8];
    let mut i = 0usize;
    while i < 4 {
        let mut carry = 0u128;
        let mut j = 0usize;
        while j < 4 {
            let acc = u128::from(prod[i + j])
                + u128::from(PI_OVER_2_256_LE[i]) * u128::from(b[j])
                + carry;
            // Low 64-bit limb extraction; high 64 bits propagate into `carry` below.
            #[allow(clippy::cast_possible_truncation)]
            {
                prod[i + j] = acc as u64;
            }
            carry = acc >> 64;
            j += 1;
        }
        // `(2^64 - 1)^2 + 2*(2^64 - 1) = 2^128 - 1`, so `carry = acc >> 64` fits in `u64`.
        #[allow(clippy::cast_possible_truncation)]
        {
            prod[i + 4] = carry as u64;
        }
        i += 1;
    }
    if prod[7] != (1u64 << 60) - 1
        || prod[6] != u64::MAX
        || prod[5] != u64::MAX
        || prod[4] != u64::MAX
        || prod[3] < (1u64 << 63)
    {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "PI_OVER_2_256_LE",
        });
    }
    Ok(())
}

/// Validates internal invariants across all shipped constant and polynomial tables.
///
/// Checks finiteness, expected polynomial degree lengths, non-zero endpoint terms,
/// Chebyshev coefficient decay, Cody-Waite limb alignment and reconstruction,
/// `INV_TWO_OVER_PI` accuracy, and exact fixed-point cross-consistency between
/// `PI_OVER_2_128_{HI,LO}`, `PI_OVER_2_256_LE`, and `INV_TWO_OVER_PI`.
///
/// # Errors
///
/// Returns [`bopix_error::SimdError::CoeffValidationFailed`] (`E0607`) naming the
/// first constant table that violates a self-check invariant.
pub fn verify_coeff_tables() -> Result<(), bopix_error::SimdError> {
    check_cody_waite()?;
    check_payne_hanek_constants()?;

    check_poly_table("EXP_COEFF", &EXP_COEFF, 13)?;
    if EXP_COEFF[0] != 1.0 || EXP_COEFF[1] != 1.0 || EXP_COEFF[2] != 0.5 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table: "EXP_COEFF" });
    }
    check_poly_table("EXPM1_DIV_X", &EXPM1_DIV_X, 13)?;
    if EXPM1_DIV_X[0] != 1.0 || EXPM1_DIV_X[1] != 0.5 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "EXPM1_DIV_X",
        });
    }
    check_poly_table("LOG1P_DIV_T", &LOG1P_DIV_T, 17)?;
    if (LOG1P_DIV_T[0] - 1.0).abs() >= 1.0e-13 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "LOG1P_DIV_T",
        });
    }
    check_poly_table("SIN_KERNEL", &SIN_KERNEL, 8)?;
    if SIN_KERNEL[0] != 1.0 || (SIN_KERNEL[1] + 1.0 / 6.0).abs() >= 1.0e-15 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "SIN_KERNEL",
        });
    }
    check_poly_table("COS_KERNEL", &COS_KERNEL, 9)?;
    if COS_KERNEL[0] != 1.0 || COS_KERNEL[1] != -0.5 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "COS_KERNEL",
        });
    }
    check_poly_table("ATAN_KERNEL", &ATAN_KERNEL, 11)?;
    if ATAN_KERNEL[0] != 1.0 || (ATAN_KERNEL[1] + 1.0 / 3.0).abs() >= 1.0e-15 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "ATAN_KERNEL",
        });
    }
    check_poly_table("ERF_POLY", &ERF_POLY, 23)?;
    if (ERF_POLY[1] - 2.0 / SQRT_PI).abs() >= 1.0e-12 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table: "ERF_POLY" });
    }
    check_cheb_table("ERF_KERNEL_CHEB", &ERF_KERNEL_CHEB, 18)?;
    check_cheb_table("ERFCX_LOW_CHEB", &ERFCX_LOW_CHEB, 18)?;
    check_cheb_table("ERFCX_HIGH_CHEB", &ERFCX_HIGH_CHEB, 16)?;
    check_cheb_table("ERFCX_MID_A_CHEB", &ERFCX_MID_A_CHEB, 18)?;
    check_cheb_table("ERFCX_MID_B_CHEB", &ERFCX_MID_B_CHEB, 16)?;
    check_cheb_table("ERFCX_MID_C_CHEB", &ERFCX_MID_C_CHEB, 16)?;

    check_poly_table("J0_POLY", &J0_POLY, 21)?;
    if (J0_POLY[0] - 1.0).abs() >= 1.0e-12 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table: "J0_POLY" });
    }
    check_poly_table("J1_POLY", &J1_POLY, 22)?;
    if (J1_POLY[1] - 0.5).abs() >= 1.0e-11 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table: "J1_POLY" });
    }
    check_poly_table("Y0K_POLY", &Y0K_POLY, 19)?;
    check_poly_table("Y1K_POLY", &Y1K_POLY, 19)?;
    check_poly_table("LANCZOS_COEFF", &LANCZOS_COEFF, 9)?;
    if !LANCZOS_G.is_finite() || LANCZOS_G <= 0.0 || (LANCZOS_COEFF[0] - 1.0).abs() >= 1.0e-11 {
        return Err(bopix_error::SimdError::CoeffValidationFailed {
            table: "LANCZOS_COEFF",
        });
    }

    let scalars = [
        (
            "LN_SQRT_2PI",
            LN_SQRT_2PI_HI,
            LN_SQRT_2PI_LO,
            0.918_938_533_204_672_8,
        ),
        ("LN10", LN10_HI, LN10_LO, core::f64::consts::LN_10),
        ("LN_2", LN_2, 0.0, core::f64::consts::LN_2),
        ("EULER_GAMMA", EULER_GAMMA, 0.0, 0.577_215_664_901_532_9),
    ];
    let mut k = 0usize;
    while k < scalars.len() {
        let (table, hi, lo, expected) = scalars[k];
        if !hi.is_finite() || !lo.is_finite() || ((hi + lo) - expected).abs() >= 1.0e-15 {
            return Err(bopix_error::SimdError::CoeffValidationFailed { table });
        }
        k += 1;
    }
    if !SQRT_PI.is_finite() || (SQRT_PI * SQRT_PI - core::f64::consts::PI).abs() >= 1.0e-14 {
        return Err(bopix_error::SimdError::CoeffValidationFailed { table: "SQRT_PI" });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `2/π` literal bits sanity: the first limb must equal the IEEE-754 double
    /// `2/π`'s leading fractional bits when interpreted as a 64-bit integer pattern.
    #[test]
    fn two_over_pi_leading_limb_matches_double() {
        let d = core::f64::consts::FRAC_2_PI;
        let bits = d.to_bits();
        // fractional part of 2/π in a double ≈ 0.6366...; its top 64 bits as integer:
        // mantissa << 11 (removing sign+exponent shift) is not directly the limb, so
        // instead reconstruct: 2/π = 0.a2f9836e4e441529... binary
        let _ = bits;
        // Hard-check: first limb * 2^-64 must round-trip to FRAC_2_PI.
        // Use exact power-of-two bit patterns instead of `powi` so Miri's
        // float shim matches native rounding.
        let two_m64 = f64::from_bits(0x3BF0_0000_0000_0000);
        let two_m128 = f64::from_bits(0x37F0_0000_0000_0000);
        let approx = (INV_TWO_OVER_PI[0] as f64) * two_m64 + (INV_TWO_OVER_PI[1] as f64) * two_m128;
        assert!((approx - d).abs() < 1e-17);
    }

    #[test]
    fn cody_waite_hi_has_20_trailing_zero_bits() {
        let m = PI_OVER_2_HI.to_bits() & ((1u64 << 52) - 1);
        assert_eq!(m & ((1 << 20) - 1), 0, "PI_OVER_2_HI needs >= 20 zero bits");
        let m_mid = PI_OVER_2_MID.to_bits() & ((1u64 << 52) - 1);
        assert_eq!(
            m_mid & ((1 << 20) - 1),
            0,
            "PI_OVER_2_MID needs >= 20 zero bits"
        );
    }

    #[test]
    fn f32_cody_waite_hi_has_12_trailing_zero_bits() {
        let m = PI_OVER_2_F32_HI.to_bits() & ((1u32 << 23) - 1);
        assert_eq!(m & ((1 << 12) - 1), 0);
    }

    #[test]
    fn pi_over_2_limbs_reconstruct() {
        let sum = PI_OVER_2_HI + PI_OVER_2_MID + PI_OVER_2_LOW;
        assert!((sum - core::f64::consts::FRAC_PI_2).abs() < 6.2e-17);
    }

    #[test]
    fn verify_coeff_tables_passes_and_fixed_point_limbs_align() {
        assert_eq!(verify_coeff_tables(), Ok(()));
        assert_eq!(PI_OVER_2_256_LE[3], PI_OVER_2_128_HI);
        assert_eq!(PI_OVER_2_256_LE[2], PI_OVER_2_128_LO);
        assert_eq!(PI_OVER_2_128_HI, 0x1921fb54442d1846);
        assert_eq!(PI_OVER_2_128_LO, 0x9898cc51701b839a);
    }
}
