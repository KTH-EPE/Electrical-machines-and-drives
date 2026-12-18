# -*- coding: utf-8 -*-
"""Equal-budget test (B, 2026-12-11): VAE-surrogate search vs FE-in-the-loop search, same space (VU, search_p),
same NSGA-II, same seeds (cold: dataset v2; warm: v2A/v2B + 64 perturbations), same pop 192.
VAE runs: the whole final front (rank 0, feasible) is FE-verified here, verification time counted in its budget.
FE runs: front at the end and at the generation where its elapsed time first reaches the VAE budget.
Quality: hypervolume of the FE-feasible points, (L, m_mag) exact 2-D and (L, m_mag, WLTC) Monte-Carlo 3-D.
    python -m topo.compare_ab --workers 256
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
REF = np.array([122.0, 1.6, 10.0])                 # L mm (cap), magnets kg, WLTC Wh/km
RUNS = [("VAE cold", "results/topo_search_v3d", "vae", 1800.0),   # v3d VU: ~1724 s per 40 gen (v3e log), no t in files
        ("VAE warm", "results/topo_search_v3e", "vae", 1800.0),
        ("FE cold", "results/topo_search_fe_cold", "fe", None),
        ("FE warm", "results/topo_search_fe_warm", "fe", None)]


def front(F):
    import opt.nsga2 as ng
    r, _ = ng.rank_crowd(F, np.zeros(len(F)))
    return np.where(r == 0)[0]


def hv2(P):
    P = P[np.all(P[:, :2] < REF[:2], 1)][:, :2]
    if not len(P):
        return 0.0
    P = P[np.argsort(P[:, 0])]
    xs = np.r_[P[:, 0], REF[0]]
    hv, ymin = 0.0, REF[1]
    for i in range(len(P)):
        ymin = min(ymin, P[i, 1])
        hv += (xs[i + 1] - xs[i]) * (REF[1] - ymin)
    return float(hv / (REF[0] - 80.0) / (REF[1] - 0.9))          # normalised by the box from (80 mm, 0.9 kg)


def hv3(P, n=400000, seed=0):
    lo = np.array([80.0, 0.9, 6.0])
    P = P[np.all(P < REF, 1)]
    if not len(P):
        return 0.0
    U = lo + np.random.default_rng(seed).random((n, 3)) * (REF - lo)
    dom = np.zeros(n, bool)
    for p in P:
        dom |= np.all(U >= p, 1)
    return float(dom.mean())


def fe_points(recs):
    return np.array([r["f"] for r in recs if r.get("cv") == 0 and r.get("stage") == "ok"]).reshape(-1, 3)


def verify_all(recs, workers):
    from topo.search import _verify_one
    t0 = time.time()
    with Pool(workers) as P:
        out = P.map(_verify_one, [(r, "") for r in recs], chunksize=1)
    pts = [o["ev"]["f"] for o in out if (o.get("ev") or {}).get("cv") == 0]
    return np.array(pts, float).reshape(-1, 3), time.time() - t0, out


def main(workers):
    os.makedirs("topo/out/compare_ab", exist_ok=True)
    S, fronts = [], {}
    for lab, folder, mode, tv in RUNS:
        gens = sorted(glob.glob(join(folder, "VU_gen_*.json")))
        if not gens:
            S.append(f"{lab}: no files in {folder}")
            continue
        last = json.load(open(gens[-1]))
        R = [r for r in last["recs"] if r.get("cv") == 0 and "pockets" in r]
        if mode == "vae":
            idx = front(np.array([r["f"] for r in R]))
            uniq = {tuple(np.round(R[i]["v"], 6)): R[i] for i in idx}
            Pfe, tver, out = verify_all(list(uniq.values()), workers)
            budget = tv + tver
            nver = len(uniq)
            S.append(f"{lab}: {len(gens) - 1} gen, VAE front {nver} designs -> FE-feasible {len(Pfe)}; "
                     f"budget search ~{tv:.0f} s + verify {tver:.0f} s = {budget:.0f} s wall on 256 cores")
            fronts[lab] = Pfe
            json.dump(dict(fe=Pfe.tolist(), vae=[uniq[k]["f"] for k in uniq], budget_s=budget), open(
                f"topo/out/compare_ab/{lab.replace(' ', '_')}.json", "w"), default=float)
            if lab == "VAE cold":
                B_cold = budget
            else:
                B_warm = budget
        else:
            T = [json.load(open(g)).get("t", np.nan) for g in gens]
            Pend = fe_points(last["recs"])
            Bv = B_cold if "cold" in lab else B_warm
            ge = next((i for i, t in enumerate(T) if t >= Bv), len(T) - 1)
            Peq = fe_points(json.load(open(gens[ge]))["recs"])
            fronts[lab + " (equal budget)"] = Peq
            fronts[lab + " (end)"] = Pend
            S.append(f"{lab}: {len(gens) - 1} gen in {T[-1]:.0f} s; equal budget {Bv:.0f} s -> gen {ge} ({T[ge]:.0f} s)")
            json.dump(dict(eq=Peq.tolist(), end=Pend.tolist(), t=T, gen_eq=ge), open(
                f"topo/out/compare_ab/{lab.replace(' ', '_')}.json", "w"), default=float)
    S.append("")
    S.append(f"{'run':28s} {'n_feas':>6s} {'L_min':>7s} {'m_min':>7s} {'W_min':>6s} {'HV2(L,m)':>9s} {'HV3':>7s}  best L (m)")
    for lab, P in fronts.items():
        if not len(P):
            S.append(f"{lab:28s} {0:6d}")
            continue
        i = int(np.argmin(P[:, 0]))
        S.append(f"{lab:28s} {len(P):6d} {P[:, 0].min():7.1f} {P[:, 1].min():7.3f} {P[:, 2].min():6.2f} "
                 f"{hv2(P):9.4f} {hv3(P):7.4f}  {P[i, 0]:.1f} ({P[i, 1]:.3f})")
    S.append("reference v2A 88.0 mm 1.063 kg 8.97 Wh/km; v2B 93.5 mm 1.039 kg 8.33 Wh/km (FE, this pipeline)")
    v2 = np.array([[88.046875, 1.0632, 8.97], [93.492, 1.0388, 8.33]])
    S.append(f"{'v2A+v2B':28s} {2:6d} {'':7s} {'':7s} {'':6s} {hv2(v2):9.4f} {hv3(v2):7.4f}")
    txt = "\n".join(S)
    print(txt)
    open("topo/out/compare_ab/summary.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=256)
    main(ap.parse_args().workers)
