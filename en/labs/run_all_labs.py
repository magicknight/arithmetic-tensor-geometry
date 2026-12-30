#!/usr/bin/env python3
"""Discover and execute all 11 pure-NumPy computation labs for
Arithmetic Tensor Geometry: Tensors, Crofton Shadows, and Adelic Bounds
with Ten NumPy Labs (Zhihua Liang):
  - crofton_preview.py (Preface opening experiment)
  - ch02_*.py .. ch09_*.py, ch11_*.py, ch15_*.py (10 chapter computation labs)

Asserts that all expected scripts exist, contain zero CJK characters, fit within
76 columns per line (for 7" x 10" print layout without code wrapping), and
terminate with exit code 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import time

LABS_DIR = Path(__file__).resolve().parent
MAX_CODE_COLS = 76
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")

EXPECTED_PREFIXES: tuple[str, ...] = (
    "crofton_preview.py",
    "ch02_",
    "ch03_",
    "ch04_",
    "ch05_",
    "ch06_",
    "ch07_",
    "ch08_",
    "ch09_",
    "ch11_",
    "ch15_",
)


def discover_labs(allow_partial: bool = False) -> tuple[list[Path], list[str]]:
    discovered: list[Path] = []
    missing: list[str] = []
    for prefix in EXPECTED_PREFIXES:
        if prefix.endswith(".py"):
            candidate = LABS_DIR / prefix
            if candidate.is_file():
                discovered.append(candidate)
            else:
                missing.append(prefix)
        else:
            matches = sorted(LABS_DIR.glob(f"{prefix}*.py"))
            if len(matches) == 1:
                discovered.append(matches[0])
            elif len(matches) == 0:
                missing.append(f"{prefix}*.py")
            else:
                raise RuntimeError(
                    f"Ambiguous lab scripts for prefix '{prefix}': "
                    f"{[m.name for m in matches]}"
                )
    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Missing {len(missing)} expected lab script(s) in {LABS_DIR}: "
            f"{', '.join(missing)}"
        )
    return discovered, missing


def audit_script_style(script: Path, max_cols: int = MAX_CODE_COLS) -> list[str]:
    issues: list[str] = []
    text = script.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
        if CJK_RE.search(line):
            issues.append(f"{script.name}:{lineno}: CJK character detected")
        if len(line) > max_cols:
            issues.append(
                f"{script.name}:{lineno}: line length {len(line)} > {max_cols} cols"
            )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all 11 English pure-NumPy labs for Arithmetic Tensor Geometry."
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Run currently available labs without failing on not-yet-authored scripts.",
    )
    parser.add_argument(
        "--skip-width-check",
        action="store_true",
        help="Skip the <= 76 column line-width check.",
    )
    args = parser.parse_args(argv)

    try:
        scripts, missing = discover_labs(allow_partial=args.allow_partial)
    except Exception as exc:
        print(f"[LAB DISCOVERY FAILED] {exc}", file=sys.stderr)
        return 1

    if missing:
        print(
            f"[WARN] Skipping {len(missing)} not-yet-present lab(s): "
            f"{', '.join(missing)}"
        )

    if not scripts:
        print("[WARN] No lab scripts found to execute.")
        return 0 if args.allow_partial else 1

    style_errors: list[str] = []
    for script in scripts:
        max_c = 10_000 if args.skip_width_check else MAX_CODE_COLS
        style_errors.extend(audit_script_style(script, max_cols=max_c))
    if style_errors:
        for err in style_errors[:25]:
            print(f"[STYLE FAIL] {err}", file=sys.stderr)
        return 1

    failures: list[tuple[str, int, str]] = []
    t0_all = time.perf_counter()

    print(f"=== Running {len(scripts)} Pure-NumPy Computation Lab(s) ===")
    for idx, script in enumerate(scripts, 1):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(LABS_DIR.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        dt = time.perf_counter() - t0
        if proc.returncode == 0:
            out_text = proc.stdout or ""
            if CJK_RE.search(out_text):
                msg = "CJK characters detected in stdout"
                print(f"  [{idx:02d}/{len(scripts):02d} FAIL] {script.name} :: {msg}")
                failures.append((script.name, 1, msg))
                continue
            first_lines = " | ".join(
                ln.strip()
                for ln in out_text.strip().splitlines()[:3]
                if ln.strip()
            )
            print(
                f"  [{idx:02d}/{len(scripts):02d} PASS] {script.name} "
                f"({dt:.2f}s) :: {first_lines}"
            )
        else:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
            print(
                f"  [{idx:02d}/{len(scripts):02d} FAIL] {script.name} "
                f"(rc={proc.returncode}, {dt:.2f}s)"
            )
            print(f"      {err_tail}")
            failures.append((script.name, proc.returncode, err_tail))

    total_dt = time.perf_counter() - t0_all
    if failures:
        print(
            f"\n[SUMMARY] {len(failures)}/{len(scripts)} lab(s) FAILED "
            f"in {total_dt:.2f}s.",
            file=sys.stderr,
        )
        return 1

    if not args.allow_partial and len(scripts) != 11:
        print(
            f"\n[SUMMARY] Expected 11 labs, only ran {len(scripts)}.",
            file=sys.stderr,
        )
        return 1

    print(
        f"\n[SUMMARY] All {len(scripts)}/{len(scripts)} pure-NumPy lab(s) "
        f"PASSED in {total_dt:.2f}s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
