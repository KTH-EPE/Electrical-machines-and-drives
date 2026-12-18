# -*- coding: utf-8 -*-
"""
Parametric topology search, search v3 (D5.5, 2026-12-11).

Why: search v2 (latent z -> decode -> topo.legalise) found nothing feasible. topo/out/diag5: the round trip of the
dataset v2 rotors through decode -> legalise -> fillet adds +111 MPa (median) and 152 / 200 fail the stress gate,
because the legalised geometry loses the centre posts, tilted bridge cuts and fillets of the rotor_param rotors;
2 / 200 dataset rotors are feasible as they are (V_1027_0009, U_2003_0015).

Here the geometry is never decoded: the decision vector is the families2 / opt.rotor_param parameter set of one
layer variant (VU, V, U, VS, S) plus stator w_t, d_s, so the rotor is built exactly (posts, bridges, fillets kept).
Per evaluation: rotor_param -> families2 checks -> centrifugal stress FE -> VAE physics heads on the rotor image
(MEC flux maps, iron-loss with FE correction; the VAE is a surrogate only) -> FE demagnetisation check (9 points,
topo.search.demag_fe; DEMAG=1, default here) -> sizing (IPOPT, k_fe 1.7) -> WLTC loss.
One NSGA-II per variant, seeded with that variant's dataset v2 designs. FE verification: topo.search verify.

    python -m topo.search_p run results/topo_search_v3 --model results/vae_topo_v2/model.pt --data results/topo_v2 \
        --pop 192 --gen 40 --workers 256
    python -m topo.search_p verify results/topo_search_v3 --k 8 --workers 64
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("DEMAG", "1")            # FE demag in the loop: v3 front all failed demag with the placeholder
import glob
import json
import sys
import time
from multiprocessing import Pool
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo import families2 as F2              # noqa: E402
from topo import search as S                  # noqa: E402

ST = dict(w_t=(3.0, 4.9), d_s=(0.0, 10.0))
NOARM = ("phiA", "wA", "tA")


def space(var):
    """ordered (name, lo, hi) of the decision vector of variant var"""
    from opt.nsga2 import BOUNDS
    b = dict(BOUNDS, **F2.WIDER.get(var, {}))
    b = {k: v for k, v in b.items() if k not in ST}
    b.update(F2.EXTRA)
    if "A" not in F2.VARIANTS[var]:
        b = {k: v for k, v in b.items() if k not in NOARM}
    b.update(ST)
    return [(k, float(lo), float(hi)) for k, (lo, hi) in b.items()]


def to_q(var, x):
    sp = space(var)
    q = {k: lo + float(np.clip(xi, 0, 1)) * (hi - lo) for (k, lo, hi), xi in zip(sp, x)}
    if "A" not in F2.VARIANTS[var]:
        q.update(phiA=45.0, wA=2.0, tA=2.5)
    w_t, d_s = q.pop("w_t"), q.pop("d_s")
    return q, w_t, d_s


def to_x(var, q, w_t, d_s):
    d = dict(q, w_t=w_t, d_s=d_s)
    return np.array([np.clip((d[k] - lo) / (hi - lo), 0, 1) if k in d else 0.5 for k, lo, hi in space(var)])


def evaluate_x(args):
    var, x = args
    from topo.core import to_json
    t0 = time.time()
    q, w_t, d_s = to_q(var, x)
    rec = dict(v=list(map(float, x)), var=var, q=q, w_t=w_t, d_s=d_s)
    try:
        pk, _ = F2.build_checked(q, var)
    except Exception as e:                                       # noqa: BLE001
        rec.update(f=[1e3, 1e2, 1e2], cv=100.0, stage="build", why=str(e)[:60])
        return rec
    rec["pockets"] = to_json(pk)
    cond = np.array([2 * (w_t - 3.0) / 1.9 - 1, 2 * d_s / 10.0 - 1], np.float32)
    return S.stress_em_size(pk, w_t, d_s, cond, rec, t0)


def seeds(data, var, n, rng):
    """dataset v2 designs of this variant: half the highest MEC torque, half random"""
    fs = sorted(glob.glob(join(data, "designs", var + "_*.json")))
    D = [json.load(open(f)) for f in fs]
    Tm = {}
    try:
        Z = np.load(join(data, "dataset.npz"))
        Tm = dict(zip([str(k) for k in Z["keys"]], Z["mec_T"].reshape(len(Z["keys"]), -1).max(1)))
    except Exception:                                            # noqa: BLE001
        pass
    D.sort(key=lambda d: -Tm.get(d["key"], 0.0))
    top = D[: n // 2]
    rest = [D[i] for i in rng.permutation(len(D))[: n - len(top)]] if len(D) > len(top) else []
    return np.array([to_x(var, d["params"], d["w_t"], d["d_s"]) for d in top + rest])


def warm(files, var, n, rng, sig=0.04):
    """opt/designs parametric optima (VU topology) + n Gaussian perturbations around them (unit box)"""
    from opt.rotor_param import DEFAULTS
    X0 = []
    for f in files:
        x = dict(json.load(open(f))["x"])
        w_t, d_s = x.pop("w_t"), x.pop("d_s")
        q = {k: DEFAULTS[k] for k in ("r_c", "r_A", "r_E", "tiltE", "tiltA")}
        q.update(x)
        X0.append(to_x(var, q, w_t, d_s))
    X0 = np.array(X0)
    P = X0[rng.integers(len(X0), size=n)] + sig * rng.standard_normal((n, X0.shape[1]))
    return np.clip(np.r_[X0, P], 0, 1)


def run(folder, model_path, data, pop=192, gen=40, workers=8, seed=1, n_seed=96, variants=None, warm_files=None, n_warm=64):
    import opt.nsga2 as ng
    os.makedirs(folder, exist_ok=True)
    json.dump(dict(model=model_path, data=data, pop=pop, gen=gen), open(join(folder, "box.json"), "w"))
    variants = variants or list(F2.VARIANTS)
    with Pool(workers, initializer=S._init, initargs=(model_path, ([0.0], [1.0]))) as P:
        for var in variants:
            if os.path.isfile(join(folder, f"{var}_gen_{gen:03d}.json")):     # resume: variant already done
                print(f"{var}: done before, skipped", flush=True)
                continue
            rng = np.random.default_rng(seed)
            nx = len(space(var))
            ng.LO, ng.HI = np.zeros(nx), np.ones(nx)
            Xs = seeds(data, var, n_seed, rng)
            if warm_files and var == "VU":                            # warm start from the parametric optima v2A/v2B
                Xs = np.r_[warm(warm_files, var, n_warm, rng), Xs]
            X = np.r_[Xs, rng.random((pop - len(Xs), nx))][:pop]
            t0 = time.time()
            R = P.map(evaluate_x, [(var, x) for x in X], chunksize=1)
            for gi in range(gen + 1):
                Fv = np.array([r["f"] for r in R])
                CV = np.array([r["cv"] for r in R])
                json.dump(dict(gen=gi, var=var, t=time.time() - t0, recs=R), open(join(folder, f"{var}_gen_{gi:03d}.json"), "w"), default=float)
                feas = CV == 0
                if gi % 5 == 0 or gi == gen:
                    Tm = [r.get("T_map_max", 0) for r in R if r.get("T_map_max")]
                    print(f"{var:3s} gen {gi:2d}: feasible {feas.sum():3d}/{len(R)}  stages "
                          f"{dict(zip(*np.unique([r['stage'] for r in R], return_counts=True)))}  cv p50 {np.median(CV):.3g}"
                          f"  T_map max {max(Tm) if Tm else 0:.0f}"
                          + (f"  best L {Fv[feas, 0].min():.1f} mm, m {Fv[feas, 1].min():.3f} kg, WLTC {Fv[feas, 2].min():.2f} Wh/km"
                             if feas.any() else "") + f"  {time.time() - t0:.0f} s", flush=True)
                if gi == gen:
                    break
                rank, cd = ng.rank_crowd(Fv, CV)
                par = ng.tournament(rng, rank, cd, pop)
                kids = []
                for a, b in zip(par[0::2], par[1::2]):
                    c1, c2 = ng.sbx(rng, X[a], X[b])
                    kids += [ng.mutate(rng, c1), ng.mutate(rng, c2)]
                K = np.clip(np.array(kids[:pop]), 0, 1)
                RK = P.map(evaluate_x, [(var, x) for x in K], chunksize=1)
                XA, RA = np.r_[X, K], R + RK
                FA = np.array([r["f"] for r in RA])
                CA = np.array([r["cv"] for r in RA])
                rank, cd = ng.rank_crowd(FA, CA)
                order = np.lexsort((-cd, rank))[:pop]
                X, R = XA[order], [RA[i] for i in order]
    # all variants' last generations -> one file for topo.search.verify
    recs = []
    for var in variants:
        last = sorted(glob.glob(join(folder, f"{var}_gen_*.json")))[-1]
        recs += json.load(open(last))["recs"]
    json.dump(dict(gen=gen, recs=recs), open(join(folder, f"gen_{gen:03d}.json"), "w"), default=float)
    print("done", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("folder")
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--pop", type=int, default=192)
    r.add_argument("--gen", type=int, default=40)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--variants", nargs="*")
    r.add_argument("--warm", nargs="*", help="opt/designs/*.json to warm-start VU with")
    v = sub.add_parser("verify")
    v.add_argument("folder")
    v.add_argument("--k", type=int, default=8)
    v.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.folder, a.model, a.data, a.pop, a.gen, a.workers, a.seed, variants=a.variants, warm_files=a.warm)
    else:
        S.verify(a.folder, a.k, a.workers)
