#!/usr/bin/env python3
"""Compare two dn_harness dump files record by record.

  compare.py A.bin B.bin [--rtol 1e-4] [--atol 1e-5] [--only PREFIX] [--json out.json]

Metric per record: max |a-b| / (atol + rtol*max(|a|,|b|)); record passes when <= 1.
Exit code 0 = all records pass and the record sets match.
Cross-platform: numpy only.
"""
import argparse
import json
import struct
import sys

import numpy as np


def load(path):
    recs = {}
    order = []
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    while off < len(data):
        (n,) = struct.unpack_from("<I", data, off); off += 4
        name = data[off:off + n].decode(); off += n
        (cnt,) = struct.unpack_from("<Q", data, off); off += 8
        arr = np.frombuffer(data, dtype="<f4", count=cnt, offset=off); off += 4 * cnt
        recs[name] = arr
        order.append(name)
    return recs, order


def compare(a, b, rtol, atol, only=None, outlier_frac=0.0, outlier_prefixes=("train.", "grad.", "upd.")):
    """outlier_frac: for training records, allow this fraction of elements to exceed the tolerance
    (activation kinks: a value within 1e-6 of 0 can take a different leaky/relu branch on CPU vs GPU,
    which changes that element's gradient by a large factor and propagates to a few neighbours)."""
    ra, oa = load(a)
    rb, _ = load(b)
    rows, ok = [], True
    for k in sorted(set(ra) | set(rb), key=lambda s: (oa.index(s) if s in ra else 1e9, s)):
        if only and not any(k.startswith(p) for p in only):
            continue
        if k not in ra or k not in rb:
            rows.append(dict(name=k, status="missing_in_" + ("A" if k not in ra else "B")))
            ok = False
            continue
        x, y = ra[k].astype(np.float64), rb[k].astype(np.float64)
        if x.shape != y.shape:
            rows.append(dict(name=k, status="shape", a=x.size, b=y.size)); ok = False; continue
        nan = bool(np.isnan(x).any() or np.isnan(y).any())
        d = np.abs(x - y)
        tol = atol + rtol * np.maximum(np.abs(x), np.abs(y))
        ratio = np.where(d == 0, 0.0, d / np.where(tol == 0, 1e-300, tol))
        score = float(np.max(ratio)) if x.size else 0.0
        good = (score <= 1.0) and not nan
        nout = int((ratio > 1.0).sum()) if x.size else 0
        if not good and not nan and outlier_frac > 0 and any(k.startswith(p) for p in outlier_prefixes) \
                and nout <= max(1, int(outlier_frac * x.size)):
            good = True
        ok &= good
        rows.append(dict(name=k, n=int(x.size), max_abs=float(d.max()) if x.size else 0.0,
                         max_rel=float(np.max(d / (np.abs(y) + 1e-12))) if x.size else 0.0,
                         score=score, nan=nan, n_out=nout, status="ok" if good else "FAIL"))
    return ok, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-5)
    ap.add_argument("--only", action="append")
    ap.add_argument("--json")
    ap.add_argument("--outlier-frac", type=float, default=0.0)
    ap.add_argument("-q", action="store_true", help="print only failures")
    a = ap.parse_args()
    ok, rows = compare(a.a, a.b, a.rtol, a.atol, a.only, a.outlier_frac)
    for r in rows:
        if a.q and r["status"] == "ok":
            continue
        if "score" in r:
            print(f"{r['status']:4s} {r['name']:<55s} n={r['n']:<9d} max_abs={r['max_abs']:.3e} "
                  f"score={r['score']:.3f}{' NaN' if r['nan'] else ''}")
        else:
            print(f"{r['status']} {r['name']}")
    nfail = sum(r["status"] != "ok" for r in rows)
    print(f"{'PASS' if ok else 'FAIL'}: {len(rows) - nfail}/{len(rows)} records within rtol={a.rtol} atol={a.atol}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(ok=ok, rows=rows), f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
