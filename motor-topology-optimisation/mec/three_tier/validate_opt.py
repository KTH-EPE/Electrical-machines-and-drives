# -*- coding: utf-8 -*-
"""
Three-tier MEC, step 3: lumped MEC (tier 1 + tier 3, uncalibrated and tier-2 calibrated) against the meshed-MEC labels of
opt designs (mec/opt_bridge.py labels: <folder>/mec/<key>.json with x and the 8 x 8 psi_d, psi_q maps, 3 positions).

Per design: torque error on the 8 x 8 grid (T > 50 Nm; |I| <= 300 A and whole grid), psi_m, drive-range peak torque
(max T over grid points with |I| <= 300 A), times. Over the designs: Spearman rank correlation of the peak torque and of
psi_m (lumped vs meshed), error spread. Run from IPMSM/:
    python -m mec.three_tier.validate_opt results/mec_v1 --n 20 --workers 20 --out results/three_tier_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from os.path import dirname, abspath, join, basename

import numpy as np

ROOT = dirname(dirname(dirname(abspath(__file__))))
sys.path.insert(0, ROOT)
from mec.opt_bridge import label_maps  # noqa: E402


def _metrics(Id, Iq, Tm, Tl):
    I = np.hypot(Id, Iq)
    out = {}
    for lab, sel in (("300", I <= 300 + 1e-9), ("all", np.ones_like(I, bool))):
        big = sel & (np.abs(Tm) > 50)
        e = Tl[big] / Tm[big] - 1 if big.any() else np.array([np.nan])
        out[f"mean_{lab}"], out[f"med_{lab}"], out[f"max_{lab}"] = (float(np.mean(e)), float(np.median(np.abs(e))),
                                                                     float(np.max(np.abs(e))))
    dr = I <= 300 + 1e-9
    out["Tpk_mesh"], out["Tpk_lump"] = float(Tm[dr].max()), float(Tl[dr].max())
    return out


def one(path):
    from mec.opt_bridge import design_mec
    from mec.lumped import rotor_graph, stator_graph, LumpedMEC
    from mec import tier2
    d = json.load(open(path))
    if label_maps(d) is None:
        return dict(key=d.get("key", basename(path)[:-5]), ok=False, err="no meshed map (ok_geom False)")
    e = label_maps(d)
    Id_g, Iq_g = np.array(e["Id"]), np.array(e["Iq"])
    PD, PQ = np.array(e["psi_d"]), np.array(e["psi_q"])
    rec = dict(key=d.get("key", basename(path)[:-5]))
    try:
        t0 = time.time()
        M = design_mec(d["x"])
        p = M.p
        G = rotor_graph(M)
        stator_graph(G, M)
        L = LumpedMEC(G, M)
        rec["psi_m_lump0"] = L.calibrate()
        rec["t_tier1"] = time.time() - t0
        ID, IQ = np.meshgrid(Id_g, Iq_g)
        Tm = 1.5 * p * (PD * IQ - PQ * ID)
        rec["psi_m_mesh"] = float(np.interp(0.0, Id_g, PD[0]))      # Iq = 0 row, Id = 0
        def lump_map():
            T = np.zeros_like(Tm)
            for a, iq in enumerate(Iq_g):
                for b, idd in enumerate(Id_g):
                    T[a, b] = L.point(idd, iq)["T_dq"]
            return T
        t0 = time.time()
        T0 = lump_map()
        rec["t_map"] = time.time() - t0
        rec.update({k + "_unc": v for k, v in _metrics(ID.ravel(), IQ.ravel(), Tm.ravel(), T0.ravel()).items()})
        M.calibrate(verbose=False)
        t0 = time.time()
        S = tier2.samples(M, verbose=False)
        rec["t_tier2_mesh"] = time.time() - t0
        t0 = time.time()
        cal = tier2.calibrate(L, M, S, verbose=False)
        rec["t_tier2_fit"] = time.time() - t0
        rec["flux_rms0"], rec["flux_rms"] = cal["rms0"], cal["rms"]
        rec["psi_m_lump1"] = L.calibrate()
        T1 = lump_map()
        rec.update({k + "_cal": v for k, v in _metrics(ID.ravel(), IQ.ravel(), Tm.ravel(), T1.ravel()).items()})
        rec["n_bridges"] = sum(e_["kind"] == "bridge" for e_ in G.edges)
        rec["bridge_w_mm"] = [round(e_["w"] * 1e3, 2) for e_ in G.edges if e_["kind"] == "bridge"]
        rec["ok"] = True
    except Exception as ex:                                        # report, do not stop the batch
        rec["ok"], rec["err"] = False, repr(ex)
    return rec


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation) if m.sum() > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="labels folder with mec/<key>.json (e.g. results/mec_v1)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(join(a.folder, "mec", "*.json")))
    rng = np.random.default_rng(a.seed)
    pick = []
    for i in rng.permutation(len(files)):                          # only designs with a meshed map (ok_geom)
        try:
            d = json.load(open(files[i]))
        except Exception:
            continue
        if d.get("ok_geom", True) and label_maps(d) is not None:
            pick.append(files[i])
        if len(pick) >= a.n:
            break
    print(f"{len(pick)} designs with meshed maps picked from {len(files)} label files", flush=True)
    files = pick
    out = a.out or join(a.folder, "three_tier")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as P:
            recs = P.map(one, files, chunksize=1)
    else:
        recs = [one(f) for f in files]
    json.dump(recs, open(join(out, "validate_opt.json"), "w"), indent=1)
    ok = [r for r in recs if r.get("ok")]
    print(f"{len(ok)} / {len(recs)} designs ok, {time.time() - t0:.0f} s")
    for r in recs:
        if not r.get("ok"):
            print("  failed", r["key"], r.get("err"))
    if not ok:
        return
    def col(k):
        return np.array([r[k] for r in ok], float)
    for tag in ("unc", "cal"):
        print(f"[{tag}] torque error per design (T > 50 Nm): |I|<=300 A median of medians {100 * np.median(col('med_300_' + tag)):.2f} %, "
              f"median of maxima {100 * np.median(col('max_300_' + tag)):.2f} %, worst {100 * np.nanmax(col('max_300_' + tag)):.1f} %; "
              f"whole grid median {100 * np.median(col('med_all_' + tag)):.2f} %, worst {100 * np.nanmax(col('max_all_' + tag)):.1f} %; "
              f"bias (mean) spread {100 * np.std(col('mean_300_' + tag)):.2f} %")
        print(f"[{tag}] Spearman drive-range peak torque {spearman(col('Tpk_mesh_' + tag), col('Tpk_lump_' + tag)):.3f}")
    print(f"psi_m: Spearman uncal {spearman(col('psi_m_mesh'), col('psi_m_lump0')):.3f}, cal {spearman(col('psi_m_mesh'), col('psi_m_lump1')):.3f}; "
          f"error median uncal {100 * np.median(np.abs(col('psi_m_lump0') / col('psi_m_mesh') - 1)):.1f} %, "
          f"cal {100 * np.median(np.abs(col('psi_m_lump1') / col('psi_m_mesh') - 1)):.1f} %")
    print(f"times per design: tier 1 {np.median(col('t_tier1')):.0f} s, lumped map (64 points) {np.median(col('t_map')):.0f} s, "
          f"tier-2 meshed solutions {np.median(col('t_tier2_mesh')):.0f} s, fit {np.median(col('t_tier2_fit')):.0f} s")


if __name__ == "__main__":
    main()
