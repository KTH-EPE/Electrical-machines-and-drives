# -*- coding: utf-8 -*-
"""Are the dataset rotors really 3x over the stress limit, or is it the sharp corners?  (2026-12-10)

diag3 part E: 6 of 726 dataset rotors pass 305 MPa at 24 360 rpm (median 800-3000 MPa); v2A / v2B (filleted) pass.
F1  v2B: its own fillets vs sharp corners vs sharp + topo.fillet, mesh h_pocket 0.10 / 0.05 (singularity check)
F2  dataset rotors (stratified by family and MEC torque): raw vs topo.fillet r 1 / 2 mm, h_pocket 0.10 / 0.05

    python -W ignore -m topo.diag4 [--n 384] [--workers 64]
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
from multiprocessing import Pool
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))

DATA = "results/topo_v1"
VARIANTS = (("raw", 0.0, 0.10), ("raw", 0.0, 0.05), ("fil1", 1.0, 0.10), ("fil1", 1.0, 0.05), ("fil2", 2.0, 0.10))


def sigma(pk, h):
    from opt.evaluate import C
    from opt.stress import rotor_stress
    from topo.core import R_R, R_I
    s = rotor_stress(pk, R_R, R_I, 4, C["n_mech"], h_pocket=h)
    return float(s["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"] / 1e6), [round(float(v), 1) for v in s["where_mm"]]


def part_f1():
    from opt import rotor_param as rp
    from topo.fillet import fillet_pockets
    x = json.load(open("opt/designs/KTH_IPMSM_v2B.json"))["x"]
    q = {k: v for k, v in x.items() if k not in ("w_t", "d_s")}
    sharp = rp.pockets(rp.build(dict(q, r_c=0.02, r_A=0.02, r_E=0.02)))
    cases = dict(own_fillets=rp.pockets(rp.build(q)), sharp=sharp, sharp_fil1=fillet_pockets(sharp, 1.0)[0],
                 sharp_fil2=fillet_pockets(sharp, 2.0)[0])
    print("== F1 v2B stress [MPa] (limit 305)", flush=True)
    for k, pk in cases.items():
        r = [sigma(pk, h) for h in (0.10, 0.05, 0.025)]
        print(f"  {k:12s} h 0.10 / 0.05 / 0.025: " + " / ".join(f"{s:.0f} at {w}" for s, w in r), flush=True)


_K = {}


def _f2_one(i):
    from topo.core import from_json, checks_generic
    from topo.fillet import fillet_pockets
    key = str(_K["keys"][i])
    J = json.load(open(join(DATA, "designs", key + ".json")))
    pk = from_json(J["pockets"])
    out = dict(i=int(i), key=key)
    for name, r, h in VARIANTS:
        p, info = (pk, {}) if r == 0 else fillet_pockets(pk, r)
        try:
            out[f"{name}_{h}"] = sigma(p, h)[0]
        except Exception as e:                                    # noqa: BLE001
            out[f"{name}_{h}"] = None
            out["err"] = repr(e)[:200]
        if r == 1.0 and h == 0.10:
            v, m = checks_generic(p)
            out.update(sharp_mag=info["sharp_magnet_corners"], bridge=m["bridge"], web=m["web"],
                       rules_ok=max(v.values()) <= 0)
    return out


def part_f2(n=384, workers=64):
    from opt.evaluate import C
    Z = np.load(join(DATA, "dataset.npz"))
    fam, keys = Z["family"], Z["keys"]
    _K["keys"] = keys
    Tm = Z["mec_T"].reshape(len(fam), -1).max(1)
    bins = (0, 200, 300, 380, 1e9)
    F = np.unique(fam)
    rng = np.random.default_rng(3)
    idx = []
    for f in F:
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = np.where((fam == f) & (Tm >= lo) & (Tm < hi))[0]
            idx += list(rng.permutation(s)[: n // (len(F) * (len(bins) - 1))])
    print(f"== F2 dataset stress, raw vs filleted, {len(idx)} designs", flush=True)
    t0 = time.time()
    with Pool(workers) as P:
        out = P.map(_f2_one, idx, chunksize=1)
    print(f"  {time.time() - t0:.0f} s", flush=True)
    for r in out:
        r["family"], r["T_max"] = str(fam[r["i"]]), float(Tm[r["i"]])
    json.dump(out, open("topo/out/diag4_F2.json", "w"), default=float)
    lim = C["sigma_lim"] / 1e6
    cols = [f"{n}_{h}" for n, _, h in VARIANTS]
    print("  family     n   " + "  ".join(f"{c:>16s}" for c in cols) + "   (median MPa / n <= 305)", flush=True)
    for f in list(F) + ["all"]:
        o = [r for r in out if f == "all" or r["family"] == f]
        row = []
        for c in cols:
            s = np.array([r[c] for r in o if r.get(c) is not None], float)
            row.append(f"{np.median(s):7.0f} / {np.sum(s <= lim):3d}" if len(s) else "-")
        print(f"  {f:9s} {len(o):3d}  " + "  ".join(f"{x:>16s}" for x in row), flush=True)
    for lo, hi in zip(bins[:-1], bins[1:]):
        o = [r for r in out if lo <= r["T_max"] < hi]
        s = np.array([r["fil1_0.1"] for r in o if r.get("fil1_0.1") is not None], float)
        print(f"  T [{lo:.0f},{hi:.0f}) fil1_0.1 median {np.median(s):.0f}  n<=305 {np.sum(s <= lim)}/{len(s)}", flush=True)
    s = np.array([[r.get("raw_0.1") or np.nan, r.get("raw_0.05") or np.nan] for r in out])
    print(f"  mesh sensitivity raw 0.05/0.10 median {np.nanmedian(s[:, 1] / s[:, 0]):.2f}", flush=True)
    s = np.array([[r.get("fil1_0.1") or np.nan, r.get("fil1_0.05") or np.nan] for r in out])
    print(f"  mesh sensitivity fil1 0.05/0.10 median {np.nanmedian(s[:, 1] / s[:, 0]):.2f}", flush=True)
    sm = np.array([r.get("sharp_mag", 0) for r in out])
    print(f"  designs with sharp magnet-iron corners: {np.sum(sm > 0)}/{len(out)}", flush=True)
    ok = sorted([r for r in out if (r.get("fil1_0.1") or 1e9) <= lim], key=lambda r: -r["T_max"])
    print("  strongest fil1-ok:", [(r["family"], r["key"], round(r["T_max"]), round(r["fil1_0.1"])) for r in ok[:12]],
          flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="12")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    if "1" in a.parts:
        part_f1()
    if "2" in a.parts:
        part_f2(a.n, a.workers)
