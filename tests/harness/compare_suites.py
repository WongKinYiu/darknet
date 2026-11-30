#!/usr/bin/env python3
"""Compare two run_suite.py output directories cfg-by-cfg.

  compare_suites.py DIR_A DIR_B [--modes fwd,train] [--rtol R] [--atol A]
                    [--only-prefix fwd.,train.] [--json out.json]

Prints one line per <cfg>.<mode>: worst record score and the first failing record.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--modes", default="fwd,train")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-5)
    ap.add_argument("--only-prefix", help="comma list of record-name prefixes to compare")
    ap.add_argument("--skip", default="", help="comma list of cfg names to skip")
    ap.add_argument("--json")
    ap.add_argument("--outlier-frac", type=float, default=0.0)
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)
    only = a.only_prefix.split(",") if a.only_prefix else None
    skip = set(filter(None, a.skip.split(",")))
    sa = json.loads((A / "status.json").read_text())
    sb = json.loads((B / "status.json").read_text())
    out, nbad = {}, 0
    for key in sorted(set(sa) & set(sb)):
        cfg, mode = key.rsplit(".", 1)
        if mode not in a.modes.split(",") or cfg in skip:
            continue
        ra, rb = sa[key].get("result", "ok"), sb[key].get("result", "ok")
        if ra not in ("ok", "CLEANUP") or rb not in ("ok", "CLEANUP"):
            print(f"n/a  {key:<34s} (A={ra}, B={rb})")
            continue
        ok, rows = compare(A / f"{key}.bin", B / f"{key}.bin", a.rtol, a.atol, only, a.outlier_frac)
        worst = max((r.get("score", 0.0) for r in rows), default=0.0)
        first = next((r for r in rows if r["status"] != "ok"), None)
        out[key] = dict(ok=ok, worst=worst, first_fail=first["name"] if first else None,
                        nfail=sum(r["status"] != "ok" for r in rows), n=len(rows))
        nbad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {key:<34s} worst={worst:9.3f} fails={out[key]['nfail']}/{len(rows)}"
              + (f"  first={first['name']}" if first else ""))
    print(f"== {len(out) - nbad}/{len(out)} cfg-modes pass (rtol={a.rtol}, atol={a.atol})")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
