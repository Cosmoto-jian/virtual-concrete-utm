#!/usr/bin/env python3
"""LaTeX table syntax audit for PHASE4_PAPER_PACKAGE.md (Round 1 review)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "PHASE4_PAPER_PACKAGE.md"


def extract_tables(text: str) -> list[tuple[int, str]]:
    tables = []
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S):
        line = text[: m.start()].count("\n") + 1
        tables.append((line, m.group(0)))
    return tables


def balanced_group(s: str, open_idx: int) -> tuple[str, int]:
    """Given s[open_idx]=='{', return (inner, index_after_closing_brace)."""
    assert s[open_idx] == "{"
    depth = 0
    j = open_idx
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : j], j + 1
        j += 1
    raise ValueError("unbalanced brace group")


def parse_col_spec(spec: str) -> int:
    ncol = 0
    i = 0
    while i < len(spec):
        ch = spec[i]
        if ch in "lcr":
            ncol += 1
            i += 1
        elif ch == "p":
            ncol += 1
            i += 1
            if i < len(spec) and spec[i] == "{":
                _, i = balanced_group(spec, i)
        else:
            i += 1
    return ncol


def strip_tex_comment(row: str) -> str:
    """Strip LaTeX comments but keep \\%."""
    out = []
    i = 0
    while i < len(row):
        if row[i] == "%" and (i == 0 or row[i - 1] != "\\"):
            break
        out.append(row[i])
        i += 1
    return "".join(out).rstrip()


def join_tabular_rows(body: str) -> list[str]:
    rows: list[str] = []
    buf: list[str] = []
    for raw in body.splitlines():
        ln = strip_tex_comment(raw.strip())
        if not ln:
            continue
        if any(x in ln for x in (r"\toprule", r"\midrule", r"\bottomrule", r"\hline", r"\addlinespace")):
            continue
        buf.append(ln)
        joined = " ".join(buf)
        # Logical row ends with \\ (not a single \ at end of \%)
        if re.search(r"(?<!\\)\\\\(\s*)$", joined):
            rows.append(joined)
            buf = []
    if buf:
        rows.append(" ".join(buf))
    return rows


def column_count(row: str) -> int:
    row = strip_tex_comment(row)
    if re.search(r"(?<!\\)\\\\(\s*)$", row):
        row = re.sub(r"(?<!\\)\\\\(\s*)$", "", row).rstrip()
    # Count unescaped & only (\& is a literal ampersand).
    return len(re.findall(r"(?<!\\)&", row)) + 1


def extract_tabular(src: str) -> tuple[str, str] | None:
    key = r"\begin{tabular}"
    i = src.find(key)
    if i < 0:
        return None
    j = i + len(key)
    while j < len(src) and src[j].isspace():
        j += 1
    if j >= len(src) or src[j] != "{":
        return None
    spec, k = balanced_group(src, j)
    end = src.find(r"\end{tabular}", k)
    if end < 0:
        return None
    return spec, src[k:end]


def audit_table(src: str, line0: int) -> list[str]:
    errs: list[str] = []
    if src.count(r"\begin{table}") != src.count(r"\end{table}"):
        errs.append(f"L{line0}: unbalanced \\begin{{table}}/\\end{{table}}")
    if src.count(r"\begin{tabular}") != src.count(r"\end{tabular}"):
        errs.append(f"L{line0}: unbalanced tabular")
    if r"\begin{tabular}" not in src:
        errs.append(f"L{line0}: missing tabular environment")

    for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
        if rule not in src:
            errs.append(f"L{line0}: missing {rule}")

    if r"\caption{" not in src:
        errs.append(f"L{line0}: missing \\caption")
    if r"\label{" not in src:
        errs.append(f"L{line0}: missing \\label")

    # Unescaped percent used as a unit (digit + %)
    for i, ln in enumerate(src.splitlines(), start=line0):
        if re.search(r"\d\s*(?<!\\)%", ln):
            errs.append(f"L{i}: unescaped % after digit (use \\%)")

    tab = extract_tabular(src)
    if not tab:
        return errs
    spec, body = tab
    ncol = parse_col_spec(spec)
    if ncol < 1:
        errs.append(f"L{line0}: could not parse column spec {{{spec}}}")
        return errs
    for row in join_tabular_rows(body):
        if r"\multicolumn" in row:
            continue
        c = column_count(row)
        if c != ncol:
            errs.append(f"L{line0}: column count {c} != tabular spec {ncol} in row: {row[:100]}")
    return errs


def main() -> int:
    text = PKG.read_text()
    tables = extract_tables(text)
    all_errs: list[str] = []
    print(f"Found {len(tables)} LaTeX table blocks in {PKG.name}")
    for line0, src in tables:
        label = re.search(r"\\label\{([^}]+)\}", src)
        lab = label.group(1) if label else "?"
        errs = audit_table(src, line0)
        status = "PASS" if not errs else "FAIL"
        print(f"  [{status}] L{line0} \\label{{{lab}}}")
        for e in errs:
            print(f"    - {e}")
            all_errs.append(e)
    if all_errs:
        print(f"\nAUDIT FAILED: {len(all_errs)} issue(s)")
        return 1
    print("\nAUDIT PASSED: all tables balanced, booktabs present, column counts consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
