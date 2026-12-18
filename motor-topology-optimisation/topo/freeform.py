# -*- coding: utf-8 -*-
"""
Free-form rotor generator for the topology VAE (dataset v3 "F", D5.6 item 2: latent search beyond the families).

Why: the latent space of a VAE trained on parametric families only interpolates between them (topo/novelty.py: 13
signatures in 22 000 training designs). A generative design space beyond the families needs training geometry beyond
them. As Nakano & Sasaki (T-Magn 2026) found, random geometry is enough for the VAE; here the random images are made
manufacturable by the same legalisation the decoder output goes through (topo/legalise.py), so the VAE learns the
legal set.

Random image (half pole, 64 x 64, r 38..80.9 mm, phi 0..22.5 deg, as topo/families2):
  1-3 barrier layers, each a 3-point polyline from near the d axis (on the axis: U / bar type crossing it; off the axis:
  V type with a centre post) to the rotor surface near the q side, random bend and width 2-6 mm -> air;
  in each layer 1-2 straight magnet segments along the polyline (thickness <= width, length 6-20 mm), Br normal to the
  segment pointing outwards (+d);
  optional air-only blobs (free flux barriers).
-> legalise (block magnets with end voids, free barriers, generic rules) -> centrifugal stress FE (<= 1.15 x limit)
-> image of the legal pockets (training image = what a legal rotor looks like).
Output layout as topo.families2 (designs/*.json with family "F", img/*.npz), so topo.labels, mec.vae and topo.novelty
run unchanged; the topology signature (topo.novelty) is stored per design.

    python -m topo.freeform probe --n 200                    (acceptance, no stress if opt.stress is unavailable)
    python -m topo.freeform sample results/topo_v3f --n 4000 --workers 256
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo.core import R_R, R_I, POLE, image, to_json                      # noqa: E402
from topo.legalise import legalise, IMG_RI                                 # noqa: E402

BR0 = 1.1823733271755525
NR = NT = 64
ACCEPT = 1.15
FILLET = float(os.environ.get("FF_FILLET", "1.0"))      # free void corners rounded (topo.fillet), as r_c of the opt rotors


def _grid():
    r = IMG_RI + (np.arange(NR) + 0.5) * (R_R - IMG_RI) / NR
    t = (np.arange(NT) + 0.5) * np.radians(POLE) / NT
    T, R = np.meshgrid(t, r)
    return R * np.cos(T), R * np.sin(T)


X_, Y_ = _grid()


def _seg_dist(px, py, a, b):
    """distance of points to segment a-b and the segment parameter"""
    d = b - a
    L2 = max(float(d @ d), 1e-12)
    s = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / L2, 0, 1)
    return np.hypot(px - a[0] - s * d[0], py - a[1] - s * d[1]), s


def random_image(rng):
    """random half-pole image [3, 64, 64] (f, Br_x, Br_y) and its generator parameters"""
    f = np.ones((NR, NT))
    bx, by = np.zeros((NR, NT)), np.zeros((NR, NT))
    nl = int(rng.integers(1, 4))
    # layer radii on the d axis, outermost first, kept apart
    x_starts = np.sort(rng.uniform(R_I + 12.0, R_R - 9.0, nl))[::-1]
    layers = []
    for x0 in x_starts:
        on_axis = rng.random() < 0.4
        y0 = 0.0 if on_axis else rng.uniform(1.0, 4.0)
        th_end = np.radians(rng.uniform(9.0, 21.0))
        r_end = R_R - rng.uniform(2.0, 5.0)
        p0 = np.array([x0, y0])
        p2 = r_end * np.array([np.cos(th_end), np.sin(th_end)])
        mid = 0.5 * (p0 + p2)
        nrm = np.array([-(p2 - p0)[1], (p2 - p0)[0]])
        nrm /= np.linalg.norm(nrm) + 1e-12
        p1 = mid + nrm * rng.uniform(-6.0, 6.0)
        w = rng.uniform(2.0, 6.0)
        pts = [p0, p1, p2]
        for a, b in zip(pts[:-1], pts[1:]):
            d, _ = _seg_dist(X_, Y_, a, b)
            f[d < w / 2] = 0.0
        # magnets: 1-2 straight pieces on the polyline segments
        mags = []
        for si in rng.choice(2, int(rng.integers(1, 3)), replace=False):
            a, b = pts[si], pts[si + 1]
            L = np.linalg.norm(b - a)
            lm = min(rng.uniform(6.0, 20.0), 0.9 * L)
            if lm < 5.0:
                continue
            s0 = rng.uniform(0, max(L - lm, 1e-6)) / L
            u = (b - a) / L
            c0 = a + u * (s0 * L)
            c1 = c0 + u * lm
            tm = rng.uniform(min(2.5, 0.9 * w), min(w, 7.0))
            d, _ = _seg_dist(X_, Y_, c0, c1)
            n = np.array([-u[1], u[0]])
            if n[0] < 0:
                n = -n                                                    # magnetised outwards (+d)
            m = d < tm / 2
            bx[m], by[m] = BR0 * n[0], BR0 * n[1]
            mags.append(dict(c0=c0.tolist(), c1=c1.tolist(), t=float(tm)))
        layers.append(dict(p=[q.tolist() for q in pts], w=float(w), on_axis=bool(on_axis), magnets=mags))
    blobs = []
    for _ in range(int(rng.poisson(0.6))):
        th = np.radians(rng.uniform(0, POLE))
        rr = rng.uniform(R_I + 10, R_R - 4)
        c = rr * np.array([np.cos(th), np.sin(th)])
        rad = rng.uniform(1.0, 3.0)
        f[np.hypot(X_ - c[0], Y_ - c[1]) < rad] = 0.0
        blobs.append(dict(c=c.tolist(), r=float(rad)))
    img = np.stack([f, bx, by]).astype(np.float32)
    return img, dict(layers=layers, blobs=blobs)


def asymmetry(pk, h=0.25):
    """fraction of pocket area not matched by its mirror image about the d axis (legalise can merge a V across the axis
    into one tilted block)"""
    from matplotlib.path import Path
    allp = np.concatenate([p for _, p, _ in pk])
    xs = np.arange(allp.real.min() - 1, allp.real.max() + 1, h)
    ym = np.abs(allp.imag).max() + 1
    ys = np.arange(-ym, ym + h / 2, h)
    Xg, Yg = np.meshgrid(xs, ys)
    pts = np.c_[Xg.ravel(), Yg.ravel()]
    occ = np.zeros(len(pts), bool)
    for _, p, _ in pk:
        occ |= Path(np.c_[p.real, p.imag]).contains_points(pts)
    occ = occ.reshape(Xg.shape)
    return float((occ ^ occ[::-1]).sum() / max(2 * occ.sum(), 1))


def sample_one(rng, stress=True):
    img0, par = random_image(rng)
    pk, info = legalise(img0)
    if pk is None:
        raise ValueError("no magnet")
    if not info.get("ok"):
        raise ValueError("rules " + ",".join(k for k, v in info["viol"].items() if v > 0))
    if asymmetry(pk) > 0.03:
        raise ValueError("asym")
    if FILLET:
        from topo.fillet import fillet_pockets
        pk = fillet_pockets(pk, r=FILLET)
        if isinstance(pk, tuple):
            pk = pk[0]
    sig = None
    if stress:
        from opt.stress import rotor_stress
        from opt.evaluate import C
        s = rotor_stress(pk, R_R, R_I, 4, C["n_mech"], h_pocket=0.1)
        sig = float(s["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"] / 1e6)
        if sig > ACCEPT * C["sigma_lim"] / 1e6:
            raise ValueError("stress")
    from topo.novelty import signature
    sg = signature(pk)
    w_t, d_s = float(rng.uniform(3.0, 4.9)), float(rng.uniform(0.0, 10.0))
    return dict(pk=pk, info=info, par=par, sigma=sig, w_t=w_t, d_s=d_s, sig=sg)


def _worker(args):
    seed, n, outdir, max_try, stress = args
    rng = np.random.default_rng(seed)
    ok, tried, why = 0, 0, {}
    while ok < n and tried < max_try:
        tried += 1
        try:
            r = sample_one(rng, stress)
        except Exception as e:                                         # noqa: BLE001
            k = (type(e).__name__ + ": " + str(e))[:60]
            why[k] = why.get(k, 0) + 1
            continue
        key = f"F_{seed}_{ok:04d}"
        D = dict(key=key, family="F", layers=str(r["sig"]["sig"]), params=r["par"], w_t=r["w_t"], d_s=r["d_s"],
                 pockets=to_json(r["pk"]), geom=r["info"].get("geom"), sigma_ucl_MPa=r["sigma"],
                 signature=[list(x) for x in r["sig"]["sig"]])
        json.dump(D, open(join(outdir, "designs", key + ".json"), "w"), default=float)
        np.savez_compressed(join(outdir, "img", key + ".npz"), img=image(r["pk"], R_i=IMG_RI * 1e-3))
        ok += 1
    return ok, tried, why


def sample(outdir, n=4000, workers=1, per_task=20, max_factor=4000, stress=True):
    from multiprocessing import Pool
    for d in ("designs", "img"):
        os.makedirs(join(outdir, d), exist_ok=True)
    jobs = [(7000 + t, per_task, outdir, per_task * max_factor, stress) for t in range(int(np.ceil(n / per_task)))]
    t0, ok, tried, why = time.time(), 0, 0, {}
    with Pool(workers) as P:
        for o, tr, w in P.imap_unordered(_worker, jobs):
            ok += o
            tried += tr
            for k, v in w.items():
                why[k] = why.get(k, 0) + v
    top = sorted(why.items(), key=lambda kv: -kv[1])[:8]
    print(f"F {ok} valid / {tried} tried ({100 * ok / max(tried, 1):.1f} %), {time.time() - t0:.0f} s; rejected: {top}",
          flush=True)
    json.dump(dict(F=dict(ok=ok, tried=tried, why=why)), open(join(outdir, "sample_stats.json"), "w"), indent=1)


def probe(n=200, seed=0, stress=True, png=None):
    from collections import Counter
    rng = np.random.default_rng(seed)
    ok, why, sigs, t0, keep = 0, {}, Counter(), time.time(), []
    for _ in range(n):
        try:
            r = sample_one(rng, stress)
            ok += 1
            sigs[r["sig"]["sig"]] += 1
            if len(keep) < 12:
                keep.append(r)
        except Exception as e:                                         # noqa: BLE001
            k = (type(e).__name__ + ": " + str(e))[:60]
            why[k] = why.get(k, 0) + 1
    print(f"F {ok}/{n} ok, {(time.time() - t0) / n:.2f} s/try, {len(sigs)} signatures; "
          f"rejected {sorted(why.items(), key=lambda kv: -kv[1])[:6]}")
    for k, v in sigs.most_common(10):
        print(f"   {k} x{v}")
    if png and keep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(3, 4, figsize=(12, 9))
        for ax, r in zip(axs.flat, keep):
            for kind, p, _ in r["pk"]:
                q = np.r_[p, p[:1]]
                ax.fill(q.real, q.imag, color="tab:red" if kind == "magnet" else "0.8", ec="k", lw=0.5)
            th = np.linspace(-np.radians(POLE), np.radians(POLE), 50)
            ax.plot(R_R * np.cos(th), R_R * np.sin(th), "k", lw=0.6)
            ax.set_aspect("equal"); ax.axis("off")
            ax.set_title(str(r["sig"]["sig"]), fontsize=7)
        for ax in list(axs.flat)[len(keep):]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(png, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("probe")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--no-stress", action="store_true")
    p.add_argument("--png", default=None)
    s = sp.add_parser("sample")
    s.add_argument("outdir")
    s.add_argument("--n", type=int, default=4000)
    s.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.n, stress=not a.no_stress, png=a.png)
    else:
        sample(a.outdir, a.n, a.workers)


if __name__ == "__main__":
    main()
