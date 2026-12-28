# Local Phase 2 Verification Gate Runner (Windows PowerShell 5.1)
# Covers all 7 workspace crates (bopix-error, bopix-mem, bopix-dtype, bopix-quant,
# bopix-array, bopix-verified, bopix-iter), uses Drive L Rust toolchains directly,
# and exits non-zero on the first failure.
#
# Switches:
#   -SkipMiri      Skip all Miri runs.
#   -SkipMsvcCheck Skip the MSVC `cargo check` gate.
#   -FastMiri      Skip the 6 heavy exhaustive/property test cases under Miri
#                  (still runs all lib/golden/regression suites across all 7 crates):
#                    - bopix-dtype::exhaustive_fp8_f16::exhaustive_f16_round_trip_and_rne_ties
#                    - bopix-dtype::exhaustive_fp8_f16::exhaustive_bf16_round_trip_and_nan_guard
#                    - bopix-array::overlap_torture::g_ov_26_brute_force_byte_set_soundness_2000
#                    - bopix-verified::golden_verified::property_5000_cases
#                    - bopix-verified::golden_verified::property_vs_corner_reference
#                    - bopix-iter::property_iter::g_it_32_property_500_cases_three_speed_vs_scalar_ref

param(
    [switch]$SkipMiri,
    [switch]$SkipMsvcCheck,
    [switch]$FastMiri
)

$ErrorActionPreference = 'Stop'
$env:CARGO_HOME = 'L:\.cargo'
$env:RUSTUP_HOME = 'L:\.rustup'

function Invoke-Gate {
    param([string]$Label, [scriptblock]$Cmd)
    Write-Host "`n=== GATE: $Label ===" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Label (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "PASSED: $Label" -ForegroundColor Green
}

Invoke-Gate 'rustfmt --check' { cargo fmt --all -- --check }
Invoke-Gate 'clippy --workspace --all-targets -D warnings' { cargo clippy --workspace --all-targets -- -D warnings }
Invoke-Gate 'no_std + wasm32-unknown-unknown check' { cargo check --workspace --no-default-features --target wasm32-unknown-unknown }
Invoke-Gate 'cargo test --workspace --all-targets (GNU debug)' { cargo test --workspace --all-targets }
Invoke-Gate 'cargo test --workspace --release (GNU release)' { cargo test --workspace --release }

if (-not $SkipMsvcCheck) {
    # Check-only gate: MSVC linker is not required/installed for this pure-Rust core workspace.
    Invoke-Gate 'cargo check --workspace (MSVC check only)' { cargo +stable-x86_64-pc-windows-msvc check --workspace }
}

Invoke-Gate 'rustdoc -D warnings' {
    $env:RUSTDOCFLAGS = '-D warnings'
    try {
        cargo doc --workspace --no-deps
    } finally {
        Remove-Item Env:RUSTDOCFLAGS -ErrorAction SilentlyContinue
    }
}

if (-not $SkipMiri) {
    $env:MIRIFLAGS = '-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check -Zmiri-tree-borrows'
    try {
        Invoke-Gate 'miri bopix-error' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-error }
        Invoke-Gate 'miri bopix-mem' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-mem }

        if ($FastMiri) {
            Write-Host "`n[FastMiri] Skipping 6 heavy exhaustive/property tests under Miri (still covered by GNU debug & release gates):" -ForegroundColor Yellow
            Write-Host "  - bopix-dtype::exhaustive_fp8_f16::exhaustive_f16_round_trip_and_rne_ties (65,536 cases)" -ForegroundColor Yellow
            Write-Host "  - bopix-dtype::exhaustive_fp8_f16::exhaustive_bf16_round_trip_and_nan_guard (65,536 cases)" -ForegroundColor Yellow
            Write-Host "  - bopix-array::overlap_torture::g_ov_26_brute_force_byte_set_soundness_2000 (2,000 random views)" -ForegroundColor Yellow
            Write-Host "  - bopix-verified::golden_verified::property_5000_cases (5,000 random cases)" -ForegroundColor Yellow
            Write-Host "  - bopix-verified::golden_verified::property_vs_corner_reference (5,000 corner cases)" -ForegroundColor Yellow
            Write-Host "  - bopix-iter::property_iter::g_it_32_property_500_cases_three_speed_vs_scalar_ref (500 random plans)" -ForegroundColor Yellow

            Invoke-Gate 'miri bopix-dtype (fast: lib + golden_dtype)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-dtype --lib --test golden_dtype
            }
            Invoke-Gate 'miri bopix-dtype (fast: fp8 exhaustive only)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-dtype --test exhaustive_fp8_f16 -- --skip exhaustive_f16_round_trip_and_rne_ties --skip exhaustive_bf16_round_trip_and_nan_guard
            }
            Invoke-Gate 'miri bopix-quant' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-quant }
            Invoke-Gate 'miri bopix-array (fast: lib + golden_array + property_torture)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-array --lib --test golden_array --test property_torture
            }
            Invoke-Gate 'miri bopix-array (fast: overlap_torture minus g_ov_26)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-array --test overlap_torture -- --skip g_ov_26_brute_force_byte_set_soundness_2000
            }
            Invoke-Gate 'miri bopix-verified (fast: lib)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-verified --lib
            }
            Invoke-Gate 'miri bopix-verified (fast: golden_verified minus 2 property sweeps)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-verified --test golden_verified -- --skip property_5000_cases --skip property_vs_corner_reference
            }
            Invoke-Gate 'miri bopix-iter (fast: lib + golden_iter)' {
                cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-iter --lib --test golden_iter
            }
        } else {
            Invoke-Gate 'miri bopix-dtype' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-dtype }
            Invoke-Gate 'miri bopix-quant' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-quant }
            Invoke-Gate 'miri bopix-array' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-array }
            Invoke-Gate 'miri bopix-verified' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-verified }
            Invoke-Gate 'miri bopix-iter' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-iter }
        }
    } finally {
        Remove-Item Env:MIRIFLAGS -ErrorAction SilentlyContinue
    }
}

Write-Host "`nALL REQUESTED PHASE 2 GATES PASSED." -ForegroundColor Green
