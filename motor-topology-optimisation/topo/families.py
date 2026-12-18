# -*- coding: utf-8 -*-
"""
pyleecan rotor-hole families for the topology-free VAE (D5.5): random designs of several IPM layouts, magnets as
rectangular blocks, the stator variables w_t, d_s of the opt run as conditions.

Each family is a list of pyleecan holes (layer 0 = outer). Parameters are drawn uniformly from wide ranges (pyleecan
semantics, m / rad) and every candidate is filtered by pyleecan's own check, an overlap test between layers and the
manufacturability rules of topo.core.checks_generic, so no family-specific rules are needed.

    python -m topo.families sample results/topo_v1 --n 2000 --workers 256        # designs/*.json, img/*.npz
    python -m topo.families gallery results/topo_v1 topo/out/families.png         # 6 designs per family
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo.core import R_R, R_I, checks_generic, image, to_json, from_json      # noqa: E402

mm = 1e-3
IMG_RI = 38e-3                       # image from r = 38 mm (hub rule: pockets above R_i + 6 = 38.5 mm)
# ranges [lo, hi]: lengths in m, angles in rad (pyleecan defaults of the probe as orientation)
RANGES = {
    "HoleM50": dict(H0=(0.5, 6), W0=(6, 30), H1=(0, 3), W1=(0.05, 0.6), H2=(0.2, 0.9), W2=(0.5, 6), H3=(3, 25), W3=(1, 10),
                    H4=(0, 1.5), W4=(4, 20)),
    "HoleM52": dict(H0=(0.5, 6), W0=(5, 40), H1=(2, 12), W3=(0.5, 6), H2=(0.1, 0.9)),
    "HoleM53": dict(H0=(0.5, 6), H1=(1, 25), W1=(0.5, 6), H2=(2, 7), W2=(0, 3), H3=(0.5, 6), W3=(4, 20), W4=(0.3, 1.3)),
    "HoleM57": dict(W0=(1.0, 2.9), H1=(0.5, 3), W1=(0.5, 6), H2=(2, 7), W2=(0, 3), W3=(0.5, 8), W4=(4, 20)),
    "HoleM58": dict(H0=(2, 7), W0=(5, 40), H1=(0.5, 8), W1=(0.5, 3), H2=(1, 15), W2=(0, 3), W3=(0.5, 6), R0=(0.5, 6)),
}
ANGLES = {("HoleM57", "W0"), ("HoleM53", "W4")}            # rad, not mm
# pyleecan ordering rules, drawn as fractions: (hole, parameter) -> parameter it is a fraction of
FRACTION = {("HoleM50", "W1"): "W0", ("HoleM50", "H2"): "H3", ("HoleM52", "H2"): "H1"}

FAMILIES = {
    "V": ["HoleM57"],
    "bar": ["HoleM52"],
    "Vweb": ["HoleM50"],
    "V_bar": ["HoleM57", "HoleM52"],
    "VV": ["HoleM57", "HoleM57"],
    "Vweb_bar": ["HoleM50", "HoleM52"],
}


def _hole(name, prm, mag_kw=None):
    mod = __import__("pyleecan.Classes." + name, fromlist=[name])
    h = getattr(mod, name)(Zh=8, **prm)
    return h


def magnet_dir(z):
    """block magnet, N pole: a magnet crossing the d axis is magnetised along +x (pole symmetry, whatever its aspect
    ratio); any other block perpendicular to its long side, pointing towards the pole surface on the d axis (R_r, 0)"""
    X = np.c_[z.real, z.imag]
    if X[:, 1].min() < -1e-6 and X[:, 1].max() > 1e-6:
        return 0.0
    c = X.mean(0)
    V = np.linalg.svd(X - c, full_matrices=False)[2]
    n = V[1]                                               # short (thickness) direction
    if np.dot(n, np.array([R_R, 0.0]) - c) < 0:
        n = -n
    return float(np.arctan2(n[1], n[0]))


def pockets_pyleecan(holes):
    """pyleecan holes (one LamHole, Zh 8, d axis on +x) -> pocket list [mm], magnetisation to +x (N pole)"""
    from pyleecan.Classes.LamHole import LamHole
    lam = LamHole(Rint=R_I * mm, Rext=R_R * mm, is_internal=True, is_stator=False, L1=0.116, hole=holes)
    pk, owner = [], []
    for ih, h in enumerate(holes):
        h.parent = lam
        h.check()
        for s in h.build_geometry():
            z = np.asarray(s.discretize(24), complex) / mm
            if np.abs(z[0] - z[-1]) < 1e-9:
                z = z[:-1]
            if "HoleMag" in s.label:
                pk.append(("magnet", z, magnet_dir(z)))
            else:
                pk.append(("void", z, None))
            owner.append(ih)
    return pk, owner


def overlap(pk, owner):
    """pockets of different holes must not overlap (pyleecan does not check layers against each other)"""
    from matplotlib.path import Path
    for i, (_, p, _) in enumerate(pk):
        P = Path(np.c_[p.real, p.imag])
        for j, (_, q, _) in enumerate(pk):
            if owner[i] != owner[j] and P.contains_points(np.c_[q.real, q.imag], radius=-1e-6).any():
                return True
    return False


def sample_one(fam, rng):
    prm = []
    for name in FAMILIES[fam]:
        d = {}
        for k, (lo, hi) in RANGES[name].items():
            v = rng.uniform(lo, hi)
            d[k] = v if (name, k) in ANGLES or (name, k) in FRACTION else v * mm
        for (hn, k), ref in FRACTION.items():
            if hn == name:
                d[k] *= d[ref]
        prm.append(d)
    if len(prm) == 2:                                    # inner layer deeper: shift its depth parameters
        for k in ("H0", "H1"):
            if k in prm[1]:
                prm[1][k] += rng.uniform(6, 20) * mm
    holes = [_hole(n, p) for n, p in zip(FAMILIES[fam], prm)]
    pk, owner = pockets_pyleecan(holes)
    if overlap(pk, owner):
        raise ValueError("layers overlap")
    viol, meas = checks_generic(pk)
    if max(viol.values()) > 0:
        raise ValueError("rules " + ",".join(k for k, v in viol.items() if v > 0))
    return prm, pk, meas


def _worker(args):
    fam, seed, n, outdir, max_try = args
    rng = np.random.default_rng(seed)
    ok, tried, why = 0, 0, {}
    while ok < n and tried < max_try:
        tried += 1
        try:
            prm, pk, meas = sample_one(fam, rng)
        except Exception as e:
            k = (type(e).__name__ + ": " + str(e))[:110]
            why[k] = why.get(k, 0) + 1
            continue
        key = f"{fam}_{seed}_{ok:04d}"
        w_t, d_s = float(rng.uniform(3.0, 4.9)), float(rng.uniform(0.0, 10.0))
        D = dict(key=key, family=fam, holes=FAMILIES[fam], params=prm, w_t=w_t, d_s=d_s, pockets=to_json(pk), geom=meas)
        json.dump(D, open(join(outdir, "designs", key + ".json"), "w"), default=float)
        np.savez_compressed(join(outdir, "img", key + ".npz"), img=image(pk, R_i=IMG_RI))
        ok += 1
    return fam, ok, tried, why


def sample(outdir, n=2000, workers=1, per_task=25, max_factor=400, fams=None):
    from multiprocessing import Pool
    for d in ("designs", "img"):
        os.makedirs(join(outdir, d), exist_ok=True)
    fams = fams or list(FAMILIES)
    jobs = [(f, 1000 * i + t, per_task, outdir, per_task * max_factor * (50 if "web" in f else 1)) for i, f in enumerate(fams)
            for t in range(int(np.ceil(n / per_task)))]
    t0, stat = time.time(), {}
    with Pool(workers) as P:
        for fam, ok, tried, why in P.imap_unordered(_worker, jobs):
            s = stat.setdefault(fam, dict(ok=0, tried=0, why={}))
            s["ok"] += ok
            s["tried"] += tried
            for k, v in why.items():
                s["why"][k] = s["why"].get(k, 0) + v
    for f, s in stat.items():
        top = sorted(s["why"].items(), key=lambda kv: -kv[1])[:6]
        print(f"{f:9s} {s['ok']:6d} valid / {s['tried']:7d} tried ({100 * s['ok'] / max(s['tried'], 1):.1f} %)  rejected: {top}")
    print(f"{time.time() - t0:.0f} s")
    json.dump(stat, open(join(outdir, "sample_stats.json"), "w"), indent=1)


def gallery(outdir, png, per=6):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = list(FAMILIES)
    fig, ax = plt.subplots(len(fams), per, figsize=(2.2 * per, 2.2 * len(fams)))
    th = np.linspace(-np.radians(22.5), np.radians(22.5), 100)
    for i, f in enumerate(fams):
        fs = sorted(glob.glob(join(outdir, "designs", f + "_*.json")))[:per]
        for j in range(per):
            a = ax[i, j]
            a.set_aspect("equal"); a.axis("off")
            a.plot(R_R * np.cos(th), R_R * np.sin(th), "k-", lw=.6)
            if j >= len(fs):
                continue
            D = json.load(open(fs[j]))
            for k, p, ang in from_json(D["pockets"]):
                z = np.r_[p, p[:1]]
                a.fill(z.real, z.imag, color="tab:red" if k == "magnet" else "0.85", ec="k", lw=.3)
                if k == "magnet":
                    c = p.mean()
                    a.arrow(c.real, c.imag, 3 * np.cos(ang), 3 * np.sin(ang), width=.25, color="k")
            a.set_xlim(35, 82); a.set_ylim(-32, 32)
            if j == 0:
                a.set_title(f, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def _fix_one(f):
    D = json.load(open(f))
    pk = from_json(D["pockets"])
    new = [(k, p, magnet_dir(p) if k == "magnet" else None) for k, p, a in pk]
    ch = any(k == "magnet" and abs(np.angle(np.exp(1j * (a - b[2])))) > 1e-6 for (k, p, a), b in zip(pk, new))
    D["pockets"] = to_json(new)
    json.dump(D, open(f, "w"), default=float)
    np.savez_compressed(join(dirname(dirname(f)), "img", D["key"] + ".npz"), img=image(new, R_i=IMG_RI))
    return ch


def fixdir(outdir, workers=32):
    """recompute the magnetisation of every stored design (magnet_dir) and its image"""
    import glob
    from multiprocessing import Pool
    with Pool(workers) as P:
        n = sum(P.map(_fix_one, sorted(glob.glob(join(outdir, "designs", "*.json"))), chunksize=50))
    print(f"{n} designs changed")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("outdir")
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--per-task", type=int, default=25)
    s.add_argument("--fams", nargs="*")
    fx = sub.add_parser("fixdir")
    fx.add_argument("outdir")
    g = sub.add_parser("gallery")
    g.add_argument("outdir")
    g.add_argument("png")
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.outdir, a.n, a.workers, a.per_task, fams=a.fams)
    elif a.cmd == "fixdir":
        fixdir(a.outdir)
    else:
        gallery(a.outdir, a.png)
