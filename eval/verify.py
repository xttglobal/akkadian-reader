"""Re-score the shipped predictions and compare with the published values.

    python -m eval.verify            # every check in eval/expected.json
    python -m eval.verify --quick    # the headline checks only

Reads eval/data/*.jsonl.gz (references, every system's output, set membership and strata) and
eval/expected.json (the published values, written by python -m eval.report). Exits non-zero if any
recomputed value differs from the published one by more than 1e-6 chrF++ points.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import checks as C
from . import score as S

HERE = Path(__file__).resolve().parent
TOL = 1e-6
HEADLINE = {("reserved_test", "primary", "overall", "reader", None),
            ("reserved_test", "primary", "novel", "reader", None),
            ("reserved_test", "primary", "overall", "tm", "reader"),
            ("dev_eval", "primary", "overall", "reader", None),
            ("dev_eval", "primary", "overall", "claude_wide", "reader"),
            ("bar", "primary", "overall", "expert", "reader")}


def compare(got: dict, want: dict) -> list[str]:
    bad = [f"{k} {got[k]} != {want[k]}" for k in ("items", "clusters") if got[k] != want[k]]
    for block in ("chrf", "diff"):
        for k, v in (want.get(block) or {}).items():
            if abs(got[block][k] - v) > TOL:
                bad.append(f"{block}.{k} {got[block][k]!r} != {v!r}")
    return bad


def label(c: dict) -> str:
    name = c["system"] + (f" (vs {c['against']})" if c.get("against") else "")
    return f"{c['split']:<13s} {c['set']:<8s} {c['subset']:<40s} {name}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true", help="headline checks only")
    args = p.parse_args(argv)
    expected = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    checks = expected["checks"]
    if args.quick:
        checks = [c for c in checks if C.key(c) in HEADLINE]
    sig = S.signature()
    print(f"chrF++ signature: {sig}" + ("" if sig == expected["signature"] else
                                        f"   (published with {expected['signature']})"))
    print(f"bootstrap: {S.RESAMPLES} cluster resamples, seed {S.SEED}, 95% percentile intervals\n")
    rows = {split: C.load(split) for split in C.FILES}
    failures = 0
    t0 = time.time()
    for c in checks:
        got = C.compute(rows[c["split"]], c)
        bad = compare(got, c)
        failures += bool(bad)
        res = f"chrF++ {S.fmt(got['chrf'])}"
        if c.get("against"):
            res += f"   {c['against']} {got['against_point']:.2f}   diff {S.fmt(got['diff'])}"
        print(f"{'ok  ' if not bad else 'FAIL'} {label(c)} n={got['items']:<6d} {res}")
        for b in bad:
            print(f"       {b}")
    print(f"\n{len(checks) - failures} of {len(checks)} checks reproduce the published values "
          f"(tolerance {TOL}); {time.time() - t0:.0f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
