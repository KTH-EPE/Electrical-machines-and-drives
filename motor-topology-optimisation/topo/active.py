# -*- coding: utf-8 -*-
"""
Active learning for the topology VAE (D5.6 item 3): pick the designs worth labelling from finished searches, label them
(meshed MEC for all, FE for all), add them to the dataset and retrain.

Acquisition (per round, k designs):
  1. exploitation: the surrogate Pareto front of the searches (rank 0, feasible), spread along the stack length (k * front);
  2. physics disagreement: for the other stress-legal candidates, the VAE's MEC head vs the meshed MEC of the same rotor
     at a few operating points (mec/mec_layer.py, ~6 s per design): the designs where the surrogate is least consistent
     with its own physics are where the latent search is extrapolating (the rest of k).
Selected designs are written in the topo.families2 layout (family "AL", designs/*.json + img/*.npz), so topo.labels
(mec, mecloss, fe) and topo.merge_npz / mec.vae train work unchanged.

    python -m topo.active select results/topo_al1 --runs results/topo_search_v3f results/topo_search_v3e \
        --model results/vae_topo_v3/model.pt --k 128 --workers 256
    (then: topo.labels mec / mecloss / fe --per-family 100000 on results/topo_al1, collect, merge, train; topo/submit_al.sh)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import glob
import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo.core import image, from_json, to_json                      # noqa: E402

OPS = ((-150.0, 150.0), (-250.0, 250.0), (-400.0, 300.0))
IMG_RI = 38e-3
_L = {}


def candidates(runs):
    """unique stress-legal records with pockets from all generation files of the runs"""
    seen, out = set(), []
    for run in runs:
        for f in sorted(glob.glob(join(run, "gen_*.json")) + glob.glob(join(run, "*_gen_*.json"))):
            for r in json.load(open(f))["recs"]:
                if "pockets" not in r or r.get("stage") != "ok":
                    continue
                key = (round(r["w_t"], 4), round(r["d_s"], 4), json.dumps(r["pockets"])[:4000])
                if key in seen:
                    continue
                seen.add(key)
                out.append(r)
    return out


def _mec_one(args):
    pk_json, w_t, d_s = args
    from mec.mec_layer import MECLayer
    if "L" not in _L:
        _L["L"] = MECLayer(ops=OPS, npos=2, R_i=IMG_RI)
    try:
        img = image(from_json(pk_json), R_i=IMG_RI)[None].astype(float)
        tooth = (w_t * 1e-3, d_s * 1e-3)
        return _L["L"].forward(img, [tooth])[0]
    except Exception:                                                # noqa: BLE001
        return None


def select(out, runs, model_path, k=128, front=0.5, n_unc=512, workers=8, seed=0, start=0):
    from multiprocessing import Pool
    import opt.nsga2 as ng
    from mec.vae import load_model, predict
    from topo.novelty import signature
    rng = np.random.default_rng(seed)
    R = candidates(runs)
    print(f"{len(R)} stress-legal candidates from {len(runs)} runs", flush=True)
    F = np.array([r["f"] for r in R])
    CV = np.array([r["cv"] for r in R])
    rank, _ = ng.rank_crowd(F, CV)
    fr = np.where((rank == 0) & (CV == 0))[0]
    fr = fr[np.argsort(F[fr, 0])]
    n_front = min(len(fr), int(round(k * front)))
    pick_f = fr[np.unique(np.round(np.linspace(0, len(fr) - 1, n_front)).astype(int))] if n_front else np.zeros(0, int)
    rest = np.setdiff1d(np.arange(len(R)), pick_f)
    sub = rng.choice(rest, min(n_unc, len(rest)), replace=False) if len(rest) else np.zeros(0, int)
    # physics disagreement: VAE MEC head vs meshed MEC at OPS
    torch, model, ck = load_model(model_path)
    from mec.vae import STATOR_LO, STATOR_HI
    imgs = np.array([image(from_json(R[i]["pockets"]), R_i=IMG_RI) for i in sub])
    cond = np.array([[R[i]["w_t"], R[i]["d_s"]] for i in sub], float)
    cn = ((cond - STATOR_LO) / (STATOR_HI - STATOR_LO) * 2 - 1).astype(np.float32)
    t0 = time.time()
    with Pool(workers) as P:
        mec = P.map(_mec_one, [(R[i]["pockets"], R[i]["w_t"], R[i]["d_s"]) for i in sub], chunksize=1)
    print(f"MEC of {len(sub)} candidates {time.time() - t0:.0f} s", flush=True)
    p = predict(torch, model, ck, imgs, cn, psi_res=False)
    I = np.linspace(-630, 0, 8)
    Q = np.linspace(0, 630, 8)
    score = np.full(len(sub), -1.0)
    for n, m in enumerate(mec):
        if m is None:
            continue
        Th, Tm = [], []
        for o, (i_d, i_q) in enumerate(OPS):
            # bilinear interpolation of the VAE map at the operating point
            from scipy.interpolate import RegularGridInterpolator as RGI
            pd = float(RGI((Q, I), p["psi_d"][n])([i_q, i_d])[0])
            pq = float(RGI((Q, I), p["psi_q"][n])([i_q, i_d])[0])
            Th.append(1.5 * 4 * (pd * i_q - pq * i_d))
            Tm.append(1.5 * 4 * (m[o, 0] * i_q - m[o, 1] * i_d))
        Th, Tm = np.array(Th), np.array(Tm)
        score[n] = float(np.max(np.abs(Th - Tm) / np.maximum(np.abs(Tm), 20.0)))
    n_unc_pick = k - len(pick_f)
    pick_u = sub[np.argsort(-score)[:n_unc_pick]]
    for d in ("designs", "img"):
        os.makedirs(join(out, d), exist_ok=True)
    sel = [("front", i) for i in pick_f] + [("uncertain", i) for i in pick_u]
    rows = []
    for n, (why, i) in enumerate(sel):
        r = R[i]
        pk = from_json(r["pockets"])
        key = f"AL_{start + n:05d}"
        sg = signature(pk)
        D = dict(key=key, family="AL", layers=str(sg["sig"]) if sg else "", params=dict(why=why, f=r["f"], cv=r["cv"]),
                 w_t=r["w_t"], d_s=r["d_s"], pockets=to_json(pk), sigma_ucl_MPa=r.get("sigma"))
        json.dump(D, open(join(out, "designs", key + ".json"), "w"), default=float)
        np.savez_compressed(join(out, "img", key + ".npz"), img=image(pk, R_i=IMG_RI))
        rows.append(dict(key=key, why=why, f=r["f"], cv=r["cv"],
                         score=float(score[list(sub).index(i)]) if i in sub else None))
    s_ok = score[score >= 0]
    summ = dict(n_candidates=len(R), n_front=int(len(pick_f)), n_uncertain=int(len(pick_u)),
                disagreement_median=float(np.median(s_ok)) if len(s_ok) else None,
                disagreement_p90=float(np.percentile(s_ok, 90)) if len(s_ok) else None,
                picked_score_min=float(np.min(score[np.argsort(-score)[:n_unc_pick]])) if n_unc_pick > 0 and len(s_ok) else None,
                rows=rows)
    json.dump(summ, open(join(out, "active_select.json"), "w"), indent=1, default=float)
    print(json.dumps({k_: v for k_, v in summ.items() if k_ != "rows"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select")
    s.add_argument("out")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--k", type=int, default=128)
    s.add_argument("--front", type=float, default=0.5)
    s.add_argument("--n-unc", type=int, default=512)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    select(a.out, a.runs, a.model, a.k, a.front, a.n_unc, a.workers, start=a.start)


if __name__ == "__main__":
    main()
