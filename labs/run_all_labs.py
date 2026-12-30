#!/usr/bin/env python3
"""Discover and execute all 11 pure-NumPy computation labs for
《算术张量几何：从多体纠缠、克罗夫顿影子到阿代尔数论界》:
  - crofton_preview.py (Preface opening experiment)
  - ch02_*.py .. ch09_*.py, ch11_*.py, ch15_*.py (10 chapter computation labs)

Asserts that all expected scripts exist and terminate with exit code 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

LABS_DIR = Path(__file__).resolve().parent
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
                    f"Ambiguous lab scripts for prefix '{prefix}': {[m.name for m in matches]}"
                )
    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Missing {len(missing)} expected lab script(s) in {LABS_DIR}: {', '.join(missing)}"
        )
    return discovered, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all 11 pure-NumPy labs for Arithmetic Tensor Geometry.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Run currently available labs without failing on not-yet-authored scripts.",
    )
    args = parser.parse_args(argv)

    try:
        scripts, missing = discover_labs(allow_partial=args.allow_partial)
    except Exception as exc:
        print(f"[LAB DISCOVERY FAILED] {exc}", file=sys.stderr)
        return 1

    if missing:
        print(f"[WARN] Skipping {len(missing)} not-yet-present lab(s): {', '.join(missing)}")

    if not scripts:
        print("[WARN] No lab scripts found to execute.")
        return 0 if args.allow_partial else 1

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
            timeout=60,
            check=False,
        )
        dt = time.perf_counter() - t0
        if proc.returncode == 0:
            first_lines = " | ".join(
                ln.strip() for ln in proc.stdout.strip().splitlines()[:3] if ln.strip()
            )
            print(f"  [{idx:02d}/{len(scripts):02d} PASS] {script.name} ({dt:.2f}s) :: {first_lines}")
        else:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
            print(f"  [{idx:02d}/{len(scripts):02d} FAIL] {script.name} (rc={proc.returncode}, {dt:.2f}s)")
            print(f"      {err_tail}")
            failures.append((script.name, proc.returncode, err_tail))

    total_dt = time.perf_counter() - t0_all
    if failures:
        print(f"\n[SUMMARY] {len(failures)}/{len(scripts)} lab(s) FAILED in {total_dt:.2f}s.", file=sys.stderr)
        return 1

    if not args.allow_partial and len(scripts) != 11:
        print(f"\n[SUMMARY] Expected 11 labs, only ran {len(scripts)}.", file=sys.stderr)
        return 1

    print(f"\n[SUMMARY] All {len(scripts)}/{len(scripts)} pure-NumPy lab(s) PASSED in {total_dt:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
