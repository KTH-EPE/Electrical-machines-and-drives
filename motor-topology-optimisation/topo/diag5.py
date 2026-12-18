# -*- coding: utf-8 -*-
"""Search v2 found nothing feasible (topo/out/cmd_log: gen 0: 68 legalise / 157 stress failures, 26 ok; the population
then sits at T_map ~ 220-226 Nm, torque-limited).  Where is the strength lost?            (2026-12-11)
  1  dataset v2 rotors as they are (MEC maps + MEC core + FE stress -> opt Sizing): is anything feasible?
  2  the same rotors through the search pipeline: encode -> decode -> legalise -> fillet -> stress -> VAE heads -> Sizing
     (topo.search.evaluate_v): stage, sigma, T_map_max and cv against the originals

    DIAG_DATA=results/topo_v2 python -W ignore -m topo.diag5 --n-per-family 40 --workers 64
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("DIAG_DATA", "results/topo_v2")
os.environ.setdefault("DIAG_MODEL", "results/vae_topo_v2/model.pt")
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo import diag3 as D3                                     # noqa: E402

DATA, MODEL = os.environ["DIAG_DATA"], os.environ["DIAG_MODEL"]


def pick(n_per_family):
    Z = np.load(join(DATA, "dataset.npz"))
    fam = Z["family"]
    Tm = Z["mec_T"].reshape(len(fam), -1).max(1)
    rng = np.random.default_rng(0)
    idx = []
    for f in np.unique(fam):
        s = np.where(fam == f)[0]
        top = s[np.argsort(-Tm[s])][: n_per_family // 2]
        idx += list(top) + list(rng.permutation(np.setdiff1d(s, top))[: n_per_family - len(top)])
    return idx, fam, Tm


_S = {}


def _rt_one(i):
    from topo import search as S
    if not _S:
        box = json.load(open(join(os.environ.get("RUN", "results/topo_search_v2"), "box.json")))
        S._init(box["model"], (box["lo"], box["hi"]))
        from mec.vae import load_data
        Dd = load_data(join(DATA, "dataset.npz"))
        _S.update(img=Dd["img"], cond=Dd["cond"], lo=np.array(box["lo"]), hi=np.array(box["hi"]))
    G = S.G
    with G["torch"].no_grad():
        mu = G["model"].encode(G["torch"].from_numpy(_S["img"][i:i + 1]))[0].numpy()[0]
    v = np.r_[np.clip((mu - _S["lo"]) / (_S["hi"] - _S["lo"]), 0, 1), (np.asarray(_S["cond"][i]) + 1) / 2]
    r = S.evaluate_v(v)
    return dict(i=int(i), stage=r.get("stage"), sigma=r.get("sigma"), T_map=r.get("T_map_max"), cv=r.get("cv"),
                viol={k: v for k, v in ((r.get("info") or {}).get("viol") or {}).items() if v and v > 0},
                legal=r.get("legal"))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-family", type=int, default=40)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    idx, fam, Tm = pick(a.n_per_family)
    t0 = time.time()
    with Pool(a.workers) as P:
        d = P.map(D3._c_one, idx, chunksize=1)
    print(f"== 1 dataset v2 as is: {len(idx)} rotors, {time.time() - t0:.0f} s", flush=True)
    lim = 336 / 1.1
    for f in list(np.unique(fam)) + ["all"]:
        o = [r for r in d if f == "all" or r["family"] == f]
        sz = [r for r in o if "viol" in r]
        feas = [r for r in sz if not any(v > 0 for v in r["viol"].values())]
        V = Counter(k for r in sz for k, v in r["viol"].items() if v > 0)
        print(f"  {f:4s} n {len(o):3d} sized {len(sz):3d} feasible {len(feas):3d}  sigma p50 "
              f"{np.median([r['sigma'] for r in sz]) if sz else np.nan:.0f}  viol {dict(V.most_common(6))}", flush=True)
    feas = sorted([r for r in d if "viol" in r and not any(v > 0 for v in r["viol"].values())], key=lambda r: r["f"][0])
    for r in feas[:8]:
        print(f"   feasible {r['family']} {r['key']} f {[round(x, 3) for x in r['f']]} sigma {r['sigma']:.0f} "
              f"T_grid_max {r.get('T_grid_max', 0):.0f}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as P:
        rt = P.map(_rt_one, idx, chunksize=1)
    print(f"== 2 round trip through the search pipeline, {time.time() - t0:.0f} s", flush=True)
    by = {r["i"]: r for r in d}
    for f in list(np.unique(fam)) + ["all"]:
        o = [r for r in rt if f == "all" or str(fam[r["i"]]) == f]
        st = Counter(r["stage"] for r in o)
        ok = [r for r in o if r["stage"] == "ok"]
        ds = [r["sigma"] - by[r["i"]].get("sigma", np.nan) for r in o if r["sigma"] is not None and "sigma" in by[r["i"]]]
        dT = [r["T_map"] / Tm[r["i"]] - 1 for r in ok if r["T_map"]]
        print(f"  {f:4s} stages {dict(st)}  d sigma p50 {np.nanmedian(ds) if ds else np.nan:+.0f} MPa  "
              f"T_map / T_orig - 1 p50 {100 * np.median(dT) if dT else np.nan:+.1f} %  feasible "
              f"{sum(1 for r in ok if not r['viol'])}", flush=True)
    json.dump(dict(direct=d, roundtrip=rt), open("topo/out/diag5.json", "w"), default=float)


if __name__ == "__main__":
    main()
