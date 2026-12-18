# -*- coding: utf-8 -*-
"""
NSGA-II (Deb et al. 2002) with constrained domination, SBX crossover and polynomial mutation, for the rotor shape
optimisation. Evaluations run in a multiprocessing pool; every evaluation is stored as <run>/evals/<id>.json, so a
restarted run re-uses them (and the generation files <run>/gen_XXX.json).

python -m opt.nsga2 --run <folder> --pop 96 --gen 60 --workers 128
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from os.path import join, dirname, abspath, isfile

import numpy as np

HERE = dirname(abspath(__file__))
sys.path.insert(0, dirname(HERE))

# design variables: name -> (lower, upper)   [mm, deg]
BOUNDS = dict(
    wV=(5.0, 16.0), tV=(2.0, 5.0), phiV=(55.0, 88.0), hV=(0.5, 4.5),
    wS=(3.0, 12.0), tS=(2.5, 6.0), phiS=(60.0, 100.0), xS=(48.0, 70.0),
    hA=(1.0, 4.5), tA=(2.5, 6.0), qA=(2.5, 6.0), gB=(2.5, 7.0), psiB=(0.0, 25.0),
    D=(1.0, 4.0), C=(1.0, 4.0), B=(1.0, 4.0), t_br=(1.0, 2.5),
    w_t=(3.0, 4.9), d_s=(0.0, 10.0),            # stator: tooth width, slot bottom moved out (V0 4.26, 0)
)
NAMES = list(BOUNDS)
LO = np.array([BOUNDS[k][0] for k in NAMES])
HI = np.array([BOUNDS[k][1] for k in NAMES])


def to_x(v):
    return {k: float(round(a, 4)) for k, a in zip(NAMES, v)}


def key_of(v):
    return hashlib.sha1(json.dumps(to_x(v), sort_keys=True).encode()).hexdigest()[:16]


def evaluate_one(args):
    v, run = args
    k = key_of(v)
    path = join(run, "evals", k + ".json")
    if isfile(path):
        try:
            d = json.load(open(path))
            return k, d["f"], d["cv"]
        except Exception:
            pass
    from opt import evaluate as ev
    t0 = time.time()
    try:
        sec = ev.section(to_x(v))
        f, cv, info = ev.objectives(sec)
        d = dict(x=to_x(v), f=f, cv=cv, info=info, sec=sec, t=time.time() - t0)
    except Exception as e:                                       # a failed evaluation is infeasible, not fatal
        f, cv = [1e3, 1e2], 1e3
        d = dict(x=to_x(v), f=f, cv=cv, error=repr(e), tb=traceback.format_exc(), t=time.time() - t0)
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), default=float)
    os.replace(tmp, path)
    return k, f, cv


# ---------------------------------------------------------------------------- NSGA-II operators
def dominates(fa, ca, fb, cb):
    if ca == 0 and cb == 0:
        return np.all(fa <= fb) and np.any(fa < fb)
    if ca == 0:
        return True
    if cb == 0:
        return False
    return ca < cb


def fronts(F, CV):
    n = len(F)
    S = [[] for _ in range(n)]
    nd = np.zeros(n, int)
    for i in range(n):
        for j in range(n):
            if i != j:
                if dominates(F[i], CV[i], F[j], CV[j]):
                    S[i].append(j)
                elif dominates(F[j], CV[j], F[i], CV[i]):
                    nd[i] += 1
    out, cur = [], [i for i in range(n) if nd[i] == 0]
    while cur:
        out.append(cur)
        nxt = []
        for i in cur:
            for j in S[i]:
                nd[j] -= 1
                if nd[j] == 0:
                    nxt.append(j)
        cur = nxt
    return out


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k])
        d[o[0]] = d[o[-1]] = np.inf
        span = F[o[-1], k] - F[o[0], k]
        if span > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def rank_crowd(F, CV):
    rank = np.zeros(len(F), int)
    cd = np.zeros(len(F))
    for r, fr in enumerate(fronts(F, CV)):
        rank[fr] = r
        cd[fr] = crowding(F[fr])
    return rank, cd


def tournament(rng, rank, cd, n):
    a, b = rng.integers(0, len(rank), (2, n))
    better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] > cd[b]))
    return np.where(better, a, b)


def sbx(rng, p1, p2, eta=15.0, pc=0.9):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > pc:
        return c1, c2
    for i in range(len(p1)):
        if rng.random() > 0.5 or abs(p1[i] - p2[i]) < 1e-12:
            continue
        x1, x2 = min(p1[i], p2[i]), max(p1[i], p2[i])
        lo, hi = LO[i], HI[i]
        u = rng.random()
        for sgn, bnd in ((1, x1 - lo), (2, hi - x2)):
            beta = 1 + 2 * bnd / (x2 - x1)
            alpha = 2 - beta ** -(eta + 1)
            bq = (u * alpha) ** (1 / (eta + 1)) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / (eta + 1))
            if sgn == 1:
                y1 = 0.5 * (x1 + x2 - bq * (x2 - x1))
            else:
                y2 = 0.5 * (x1 + x2 + bq * (x2 - x1))
        y1, y2 = np.clip(y1, lo, hi), np.clip(y2, lo, hi)
        if rng.random() < 0.5:
            y1, y2 = y2, y1
        c1[i], c2[i] = y1, y2
    return c1, c2


def mutate(rng, x, eta=20.0, pm=None):
    pm = pm or 1.0 / len(x)
    y = x.copy()
    for i in range(len(x)):
        if rng.random() < pm:
            lo, hi = LO[i], HI[i]
            d1, d2 = (y[i] - lo) / (hi - lo), (hi - y[i]) / (hi - lo)
            u = rng.random()
            if u < 0.5:
                dq = (2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)) ** (1 / (eta + 1)) - 1
            else:
                dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)) ** (1 / (eta + 1))
            y[i] = np.clip(y[i] + dq * (hi - lo), lo, hi)
    return y


def seeds():
    from opt import rotor_param as rp
    v0 = dict(rp.V0_LIKE, w_t=4.257228, d_s=0.0)
    s = [np.array([v0[k] for k in NAMES])]
    for st in ((3.6, 5.0), (3.4, 8.0)):
        v1 = dict(v0, D=1.56, C=2.52, B=2.88, t_br=1.6, w_t=st[0], d_s=st[1])
        s.append(np.array([v1[k] for k in NAMES]))
    return [np.clip(v, LO, HI) for v in s]


def lhs(rng, n):
    u = (rng.permuted(np.tile(np.arange(n), (len(NAMES), 1)), axis=1).T + rng.random((n, len(NAMES)))) / n
    return LO + u * (HI - LO)


def feasible_lhs(rng, n, max_draw=200000):
    """LHS samples filtered on the (cheap) rotor geometry checks, so that the first generation is FE-evaluable"""
    import warnings
    from opt import rotor_param as rp
    out, drawn = [], 0
    while len(out) < n and drawn < max_draw:
        for v in lhs(rng, 500):
            drawn += 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    vi, _ = rp.checks(rp.build(to_x(v)))
            except Exception:
                continue
            if max(vi.values()) <= 0:
                out.append(v)
                if len(out) == n:
                    break
    return out


def run(folder, pop=96, gen=60, workers=8, seed=1):
    os.makedirs(join(folder, "evals"), exist_ok=True)
    rng = np.random.default_rng(seed)
    g0 = sorted(f for f in os.listdir(folder) if f.startswith("gen_") and f.endswith(".json"))
    pool = Pool(workers, maxtasksperchild=20)
    ev = lambda X: [r[1:] for r in pool.map(evaluate_one, [(x, folder) for x in X], chunksize=1)]
    if g0:
        st = json.load(open(join(folder, g0[-1])))
        X = np.array(st["X"]); F = np.array(st["F"]); CV = np.array(st["CV"]); start = st["gen"] + 1
        rng = np.random.default_rng(seed + start)
        print(f"resume from {g0[-1]}", flush=True)
    else:
        X = np.vstack(seeds() + feasible_lhs(rng, pop - 3))
        R = ev(X)
        F = np.array([r[0] for r in R], float); CV = np.array([r[1] for r in R], float)
        start = 1
        save(folder, 0, X, F, CV)
    for gi in range(start, gen + 1):
        t0 = time.time()
        rank, cd = rank_crowd(F, CV)
        par = tournament(rng, rank, cd, pop)
        kids = []
        for k in range(0, pop, 2):
            c1, c2 = sbx(rng, X[par[k]], X[par[(k + 1) % pop]])
            kids += [mutate(rng, c1), mutate(rng, c2)]
        Xk = np.array(kids[:pop])
        R = ev(Xk)
        Fk = np.array([r[0] for r in R], float); CVk = np.array([r[1] for r in R], float)
        XA, FA, CA = np.vstack([X, Xk]), np.vstack([F, Fk]), np.r_[CV, CVk]
        rank, cd = rank_crowd(FA, CA)
        order = np.lexsort((-cd, rank))[:pop]
        X, F, CV = XA[order], FA[order], CA[order]
        save(folder, gi, X, F, CV)
        feas = CV == 0
        msg = f"gen {gi}: {feas.sum()} feasible"
        if feas.any():
            msg += f", L min {F[feas, 0].min():.1f} mm, magnets min {F[feas, 1].min():.3f} kg"
        print(msg + f"  ({time.time() - t0:.0f} s)", flush=True)
    pool.close()


def save(folder, gi, X, F, CV):
    json.dump(dict(gen=gi, names=NAMES, X=X.tolist(), F=F.tolist(), CV=CV.tolist(),
                   keys=[key_of(x) for x in X]), open(join(folder, f"gen_{gi:03d}.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pop", type=int, default=96)
    ap.add_argument("--gen", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    run(a.run, a.pop, a.gen, a.workers, a.seed)
