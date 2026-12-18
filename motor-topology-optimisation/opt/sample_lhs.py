# -*- coding: utf-8 -*-
"""
Space-filling training data for the cross-section surrogate (D5.5 AI framework).

The NSGA-II history (results/<run>/evals) is biased towards the Pareto region; this script adds a Latin-hypercube
sample of the same 19 variables (nsga2.BOUNDS), filtered on the cheap rotor geometry checks. Every sample is evaluated
with evaluate.section and stored in the same format as nsga2.evaluate_one (<run>/evals/<key>.json, plus "source").

Differences from the optimisation run:
  --em-all     EM maps also for rotors above the stress limit (section(skip_em_if=inf)); the optimiser skips them,
               but a surrogate must not have a hole there. Default on.
  --no-sizing  skip evaluate.objectives (L, Nt, a, KPI...); the surrogate needs only the cross-section. Default: sizing
               on, so that the end labels (L, eta_KPI...) are available for an end-to-end comparison.

python -m opt.sample_lhs --run results/lhs_run1 --n 5000 --workers 256
Re-running the same command continues: finished evaluations are re-used, the feasible sample is stored once.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from os.path import join, dirname, abspath, isfile

import numpy as np

HERE = dirname(abspath(__file__))
sys.path.insert(0, dirname(HERE))

from opt.nsga2 import NAMES, LO, HI, lhs, to_x, key_of      # noqa: E402


def _geom_ok(v):
    from opt import rotor_param as rp
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vi, _ = rp.checks(rp.build(to_x(v)))
        return bool(max(vi.values()) <= 0)
    except Exception:
        return False


def feasible_sample(pool, rng, n, batch=4096, max_draw=2_000_000):
    """LHS batches checked in parallel; the first n geometry-feasible points are kept (order of the draw)"""
    out, drawn = [], 0
    while len(out) < n and drawn < max_draw:
        V = lhs(rng, batch)
        ok = pool.map(_geom_ok, list(V), chunksize=16)
        drawn += batch
        out += [v for v, k in zip(V, ok) if k]
        print(f"  drawn {drawn}, feasible {len(out)} ({len(out) / drawn:.1%})", flush=True)
    return np.array(out[:n]), drawn


def evaluate_one(args):
    v, run, em_all, sizing = args
    k = key_of(v)
    path = join(run, "evals", k + ".json")
    if isfile(path):
        return k, True
    from opt import evaluate as ev
    t0 = time.time()
    d = dict(x=to_x(v), source="lhs")
    try:
        sec = ev.section(to_x(v), skip_em_if=np.inf if em_all else 1.15)
        d["sec"] = sec
        if sizing:
            f, cv, info = ev.objectives(sec)
            d.update(f=f, cv=cv, info=info)
    except Exception as e:
        d.update(error=repr(e), tb=traceback.format_exc())
    d["t"] = time.time() - t0
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), default=float)
    os.replace(tmp, path)
    return k, "error" not in d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=101)            # differs from the NSGA-II seeds
    ap.add_argument("--no-em-all", dest="em_all", action="store_false")
    ap.add_argument("--no-sizing", dest="sizing", action="store_false")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(join(a.run, "evals"), exist_ok=True)
    pool = Pool(a.workers, maxtasksperchild=20)
    sfile = join(a.run, "lhs_sample.json")
    if isfile(sfile):
        st = json.load(open(sfile))
        X = np.array(st["X"])
        print(f"sample re-used: {len(X)} points", flush=True)
    else:
        t0 = time.time()
        X, drawn = feasible_sample(pool, np.random.default_rng(a.seed), a.n)
        json.dump(dict(names=NAMES, lo=LO.tolist(), hi=HI.tolist(), seed=a.seed, n_drawn=drawn,
                       acceptance=len(X) / drawn, X=X.tolist(), keys=[key_of(v) for v in X]),
                  open(sfile, "w"))
        print(f"geometry filter: {len(X)} of {drawn} ({time.time() - t0:.0f} s)", flush=True)
    t0, done, bad = time.time(), 0, 0
    for k, ok in pool.imap_unordered(evaluate_one, [(v, a.run, a.em_all, a.sizing) for v in X], chunksize=1):
        done += 1
        bad += not ok
        if done % 100 == 0 or done == len(X):
            print(f"  {done}/{len(X)} evaluated, {bad} errors, {time.time() - t0:.0f} s", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
