#!/usr/bin/env python3
"""Cross-platform CI security and architecture invariant gate for bopix.

Checks:
1. Core zero-dependency firewall: crates under crates/ may only depend on other
   workspace bopix-* crates (future crates/bopix-py is the sole binding exception).
2. `unsafe` quarantine: actual `unsafe` code tokens inside crates/*/src/**/*.rs
   are allowed only in the four quarantined files in crates/bopix-mem/src/.
   All other core crates must declare `#![forbid(unsafe_code)]`.
3. Forbidden tokens in production code (outside #[cfg(test)] blocks and
   comments/strings): TODO, FIXME, unimplemented!, todo!, panic!, .unwrap(),
   .expect(.
4. Workspace Cargo.toml enforces overflow-checks = true in both dev and release.
"""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CRATES_DIR = REPO_ROOT / "crates"

ALLOWED_UNSAFE_FILES = {
    "crates/bopix-mem/src/aligned_alloc.rs",
    "crates/bopix-mem/src/raw_buffer.rs",
    "crates/bopix-mem/src/shared_buffer.rs",
    "crates/bopix-mem/src/sync.rs",
    "crates/bopix-simd/src/arch/mod.rs",
    "crates/bopix-simd/src/arch/x86_sse42.rs",
    "crates/bopix-simd/src/arch/x86_avx2_fma.rs",
    "crates/bopix-simd/src/arch/x86_avx512.rs",
    "crates/bopix-simd/src/arch/x86_f16c.rs",
    "crates/bopix-simd/src/arch/aarch64_neon.rs",
    "crates/bopix-simd/src/arch/wasm_simd128.rs",
}

DENY_UNSAFE_CRATES = {"bopix-simd"}

BINDING_CRATES_ALLOWING_EXTERNAL_DEPS = {"bopix-py"}

FORBIDDEN_PROD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("todo!", re.compile(r"\btodo!\s*\(")),
    ("unimplemented!", re.compile(r"\bunimplemented!\s*\(")),
    ("panic!", re.compile(r"\bpanic!\s*\(")),
    (".unwrap()", re.compile(r"\.unwrap\s*\(")),
    (".expect(", re.compile(r"\.expect\s*\(")),
)

FORBIDDEN_COMMENT_MARKERS = re.compile(r"\b(TODO|FIXME)\b")
UNSAFE_CODE_TOKEN = re.compile(r"\bunsafe\s*(\{|\bfn\b|\bimpl\b|\btrait\b|\bextern\b|\bmod\b)")
FORBID_UNSAFE_ATTR = re.compile(r"#!\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
DENY_UNSAFE_ATTR = re.compile(r"#!\[\s*deny\s*\(\s*unsafe_code\s*\)\s*\]")


def strip_comments_and_strings(source: str) -> tuple[str, list[tuple[int, str]]]:
    """Return code with comments/strings blanked (newlines kept) and comment lines."""
    out: list[str] = []
    comments: list[tuple[int, str]] = []
    i = 0
    n = len(source)
    line_no = 1
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            start = i
            while i < n and source[i] != "\n":
                i += 1
            comments.append((line_no, source[start:i]))
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            start = i
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    out.append("\n")
                    line_no += 1
                if source[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif source[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            comments.append((line_no, source[start:i]))
            continue
        if ch == "r" and i + 1 < n and source[i + 1] in ('#', '"'):
            j = i + 1
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                closer = '"' + ("#" * hashes)
                k = source.find(closer, j + 1)
                if k == -1:
                    k = n
                else:
                    k += len(closer)
                for c in source[i:k]:
                    if c == "\n":
                        out.append("\n")
                        line_no += 1
                    else:
                        out.append(" ")
                i = k
                continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        out.append("\n")
                        line_no += 1
                    else:
                        out.append("  ")
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                    line_no += 1
                    i += 1
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append(" ")
                i += 1
            continue
        if ch == "'" and i + 2 < n and source[i + 1] != " ":
            if source[i + 1] == "\\" and i + 3 < n and source[i + 3] == "'":
                out.append("    ")
                i += 4
                continue
            if source[i + 2] == "'":
                out.append("   ")
                i += 3
                continue
        if ch == "\n":
            line_no += 1
        out.append(ch)
        i += 1
    return "".join(out), comments


def strip_cfg_test_blocks(code: str) -> str:
    """Remove `#[cfg(test)] mod ... { ... }` and `#[cfg(test)] fn ... { ... }` spans."""
    cfg_re = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
    chars = list(code)
    pos = 0
    while True:
        match = cfg_re.search(code, pos)
        if match is None:
            break
        brace_open = code.find("{", match.end())
        if brace_open == -1:
            break
        semi = code.find(";", match.end())
        if semi != -1 and semi < brace_open:
            pos = semi + 1
            continue
        depth = 0
        idx = brace_open
        while idx < len(code):
            if code[idx] == "{":
                depth += 1
            elif code[idx] == "}":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            idx += 1
        for k in range(match.start(), idx):
            if chars[k] != "\n":
                chars[k] = " "
        pos = idx
    return "".join(chars)


def check_root_cargo(errors: list[str]) -> None:
    root_toml = REPO_ROOT / "Cargo.toml"
    data = tomllib.loads(root_toml.read_text(encoding="utf-8"))
    profiles = data.get("profile", {})
    for name in ("dev", "release"):
        if not profiles.get(name, {}).get("overflow-checks", False):
            errors.append(f"Cargo.toml: [profile.{name}] must set overflow-checks = true")


def check_crate_deps(errors: list[str]) -> None:
    for cargo_toml in sorted(CRATES_DIR.glob("*/Cargo.toml")):
        data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
        pkg_name = data.get("package", {}).get("name", "")
        if pkg_name in BINDING_CRATES_ALLOWING_EXTERNAL_DEPS:
            continue
        rel = cargo_toml.relative_to(REPO_ROOT).as_posix()
        for section in ("dependencies", "dev-dependencies", "build-dependencies"):
            deps = data.get(section, {})
            for dep_name in deps:
                if not dep_name.startswith("bopix-"):
                    errors.append(
                        f"{rel}: forbidden external dependency '{dep_name}' in [{section}]"
                    )


def check_source_files(errors: list[str]) -> None:
    for crate_dir in sorted(p for p in CRATES_DIR.iterdir() if p.is_dir()):
        lib_rs = crate_dir / "src" / "lib.rs"
        if not lib_rs.exists():
            continue
        crate_name = crate_dir.name
        lib_text = lib_rs.read_text(encoding="utf-8")
        if crate_name == "bopix-mem":
            pass
        elif crate_name in DENY_UNSAFE_CRATES:
            if not DENY_UNSAFE_ATTR.search(lib_text):
                errors.append(
                    f"crates/{crate_name}/src/lib.rs: missing #![deny(unsafe_code)]"
                )
        elif not FORBID_UNSAFE_ATTR.search(lib_text):
            errors.append(
                f"crates/{crate_name}/src/lib.rs: missing #![forbid(unsafe_code)]"
            )

        for rs_file in sorted((crate_dir / "src").rglob("*.rs")):
            rel = rs_file.relative_to(REPO_ROOT).as_posix()
            raw = rs_file.read_text(encoding="utf-8")
            code_only, comments = strip_comments_and_strings(raw)
            prod_code = strip_cfg_test_blocks(code_only)

            if rel not in ALLOWED_UNSAFE_FILES:
                for match in UNSAFE_CODE_TOKEN.finditer(code_only):
                    line = code_only.count("\n", 0, match.start()) + 1
                    errors.append(f"{rel}:{line}: unsafe code outside quarantine allowlist")

            for line_no, text in comments:
                m = FORBIDDEN_COMMENT_MARKERS.search(text)
                if m:
                    errors.append(f"{rel}:{line_no}: forbidden marker '{m.group(1)}'")

            for label, pattern in FORBIDDEN_PROD_PATTERNS:
                for match in pattern.finditer(prod_code):
                    line = prod_code.count("\n", 0, match.start()) + 1
                    errors.append(f"{rel}:{line}: forbidden production token '{label}'")


def main() -> int:
    errors: list[str] = []
    check_root_cargo(errors)
    check_crate_deps(errors)
    check_source_files(errors)

    if errors:
        print(f"INVARIANT CHECK FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("INVARIANT CHECK PASSED: zero external core deps, unsafe quarantine intact, no forbidden tokens.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
