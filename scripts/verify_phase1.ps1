# Local Phase 1 Verification Gate Runner (Windows PowerShell 5.1)
# Uses Drive L Rust toolchains directly and exits non-zero on the first failure.

param(
    [switch]$SkipMiri,
    [switch]$SkipMsvc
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

if (-not $SkipMsvc) {
    Invoke-Gate 'cargo test --workspace (MSVC debug)' { cargo +stable-x86_64-pc-windows-msvc test --workspace }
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
        Invoke-Gate 'miri bopix-dtype' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-dtype }
        Invoke-Gate 'miri bopix-quant' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-quant }
        Invoke-Gate 'miri bopix-array' { cargo +nightly-x86_64-pc-windows-gnu miri test -p bopix-array }
    } finally {
        Remove-Item Env:MIRIFLAGS -ErrorAction SilentlyContinue
    }
}

Write-Host "`nALL REQUESTED PHASE 1 GATES PASSED." -ForegroundColor Green
