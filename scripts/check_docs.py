#!/usr/bin/env python3
"""Validate bopix in-repo engineering wiki under docs/.

Checks:
1. Every `crates/*/src/**/*.rs` file is registered in `docs/index.md`.
2. Every relative Markdown link inside `docs/**/*.md` resolves to an existing file.
3. No Axiom-style `[[wikilinks]]` appear outside fenced code blocks or inline code
   (GitHub does not render wikilinks natively).
4. With `--warn-stale`, compare each doc page's `source_sha256` (12-char prefix)
   against the live source file and emit advisory warnings without failing.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CRATES_DIR = REPO_ROOT / "crates"
DOCS_DIR = REPO_ROOT / "docs"
INDEX_MD = DOCS_DIR / "index.md"

MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
WIKILINK_RE = re.compile(r"\[\[[^\[\]]+\]\]")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def sha12(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def parse_frontmatter(text: str) -> dict[str, str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta


def strip_code(text: str) -> str:
    no_fences = FENCE_RE.sub("", text)
    return INLINE_CODE_RE.sub("", no_fences)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate docs/ engineering wiki")
    parser.add_argument(
        "--warn-stale",
        action="store_true",
        help="Warn when a doc page's source_sha256 differs from live source bytes",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    if not INDEX_MD.exists():
        print("DOCS CHECK FAILED: docs/index.md does not exist", file=sys.stderr)
        return 1

    index_text = INDEX_MD.read_text(encoding="utf-8")
    src_files = sorted(CRATES_DIR.glob("*/src/**/*.rs"))
    for src in src_files:
        rel = src.relative_to(REPO_ROOT).as_posix()
        if rel not in index_text:
            errors.append(f"docs/index.md: missing registry entry for {rel}")

    md_files = sorted(DOCS_DIR.rglob("*.md"))
    for md in md_files:
        raw = md.read_text(encoding="utf-8")
        cleaned = strip_code(raw)
        rel_md = md.relative_to(REPO_ROOT).as_posix()

        for wl in WIKILINK_RE.finditer(cleaned):
            errors.append(f"{rel_md}: raw wikilink '{wl.group(0)}' (use relative Markdown links)")

        for match in MD_LINK_RE.finditer(cleaned):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel_md}: broken relative link '{target}'")

        if args.warn_stale:
            meta = parse_frontmatter(raw)
            src_rel = meta.get("source")
            recorded = meta.get("source_sha256")
            if src_rel and recorded:
                src_path = REPO_ROOT / src_rel
                if not src_path.exists():
                    errors.append(f"{rel_md}: frontmatter source '{src_rel}' does not exist")
                elif src_path.is_file():
                    live = sha12(src_path)
                    if live != recorded:
                        warnings.append(
                            f"{rel_md}: stale hash for {src_rel} (doc={recorded}, live={live})"
                        )

    for w in warnings:
        print(f"WARNING: {w}")

    if errors:
        print(f"DOCS CHECK FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"DOCS CHECK PASSED: {len(src_files)} source files indexed, "
        f"{len(md_files)} doc pages verified, {len(warnings)} stale warning(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
