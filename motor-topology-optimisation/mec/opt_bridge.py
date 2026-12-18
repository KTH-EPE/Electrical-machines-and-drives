# -*- coding: utf-8 -*-
"""
Bridge between the shape optimiser (opt/: 19 design variables, rotor_param + parallel-tooth stator) and the MEC
(mec/pmsm_json.py MBGRN), for the training data of the physics-informed VAE (D5.5):

- design_mec(x):   JsonPMSM of the design (V0 JSON for winding, materials, magnet grade, bore; rotor pockets from
                   opt.rotor_param; stator teeth w_t, slot bottom + d_s as opt.geom.stator_variant)
- design_image(x): rotor image of half a pole on a uniform polar raster (r x theta, d axis at theta = 0), channels
                   iron fraction f, magnet remanence Br_x, Br_y in the pole frame [T]; the same rasteriser as the MEC
- mec_maps(x):     psi_d, psi_q, T_dq on the FE grid of evaluate.em_maps (Id -630..0, Iq 0..630, 8 x 8) + psi_m,
                   so that FE - MEC residuals are point by point

Batch (one Arrhenius node, multiprocessing; resubmit to continue, finished designs are skipped):
  python -m mec.opt_bridge labels results/opt_run2 [results/lhs_run1 ...] --out results/mec_v1 --workers 256
  python -m mec.opt_bridge collect results/mec_v1 --out results/mec_v1/dataset    -> dataset.npz (X, images, MEC maps,
                                                                                    FE maps where available, keys)
  python -m mec.opt_bridge compare results/mec_v1/dataset.npz       -> MEC vs FE: torque error, Spearman at ~I_lim
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
from os.path import join, dirname, abspath, isfile

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

from mec.pmsm_json import JsonPMSM          # noqa: E402

V0_JSON = join(ROOT, "data", "machines", "ODYSSEV_Gmix_N33_11t8p_L116_NO25.json")
GRID_I, N_GRID = 630.0, 8                  # = opt.evaluate C["grid_I"], C["n_grid"]
MEC_DEFAULT = dict(nth=144, hr=0.5e-3, hs=0.5e-3, sub=4, npos=3)


def label_maps(d):
    """meshed-MEC maps of a label record; labels written before the EMC -> MEC rename carry the key 'emc'"""
    return d.get("mec", d.get("emc"))


def pockets_m(x):
    """opt design -> [(kind, complex polygon [m], magnetisation angle [rad] or None)], pole frame"""
    from opt import rotor_param as rp
    q = {k: v for k, v in x.items() if k not in ("w_t", "d_s")}
    g = rp.build(q)
    return [(k, np.asarray(p) * 1e-3, a) for k, p, a in rp.pockets(g)], g


def design_mec(x, nth=144, hr=0.5e-3, hs=0.5e-3, sub=4, **kw):
    from opt.evaluate import C
    holes, _ = pockets_m(x)
    tooth = (float(x.get("w_t", C["w_t0"])) * 1e-3, float(x.get("d_s", 0.0)) * 1e-3)
    return JsonPMSM(V0_JSON, nth=nth, hr=hr, hs=hs, sub=sub, holes=holes, tooth=tooth, **kw)


def design_image(x, nr=64, nt=64, sub=4, R_i=42e-3, R_r=80.898036e-3):
    """[3, nr, nt] float32: f, Br_x, Br_y on r in [R_i, R_r] (uniform; below 42 mm the rotor is plain iron in all designs), theta in [0, pi/8] (half pole, d axis at 0)"""
    holes, _ = pockets_m(x)
    return image_from_holes(holes, nr, nt, sub, R_i, R_r)


def image_from_holes(holes, nr=64, nt=64, sub=4, R_i=42e-3, R_r=80.898036e-3):
    """rotor image of any pole-frame hole list [m] (opt designs, pyleecan families, legalised VAE rotors)"""
    from matplotlib.path import Path
    tau = np.pi / 4
    u = (np.arange(sub) + 0.5) / sub
    r = R_i + (np.arange(nr)[:, None] + u[None, :]).ravel() * (R_r - R_i) / nr
    t = (np.arange(nt)[:, None] + u[None, :]).ravel() * (tau / 2) / nt
    T, R = np.meshgrid(t, r)
    xy = np.c_[(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]
    code = np.ones(T.shape, int)
    bx, by = np.zeros(T.shape), np.zeros(T.shape)
    Br = 1.1823733271755525
    for kind, poly, ang in holes:
        ins = Path(np.c_[poly.real, poly.imag]).contains_points(xy).reshape(T.shape)
        if kind == "magnet":
            code[ins] = 2
            bx[ins], by[ins] = Br * np.cos(ang), Br * np.sin(ang)
        else:
            code[ins] = 0
    blk = lambda Z: Z.reshape(nr, sub, nt, sub).mean(axis=(1, 3))
    return np.stack([blk(code == 1), blk(bx), blk(by)]).astype(np.float32)


def mec_maps(x, npos=3, holes=None, tooth=None, **mec_kw):
    """x: opt design; or holes [m] + tooth (w_t, d_s) [m] for any pocket rotor (topo/)"""
    t0 = time.time()
    if holes is not None:
        kw = {**dict(nth=144, hr=0.5e-3, hs=0.5e-3, sub=4), **mec_kw}
        M = JsonPMSM(V0_JSON, holes=holes, tooth=tooth, **kw)
    else:
        M = design_mec(x, **mec_kw)
    psi_m = M.calibrate(verbose=False)
    Id = np.linspace(-GRID_I, 0, N_GRID)
    Iq = np.linspace(0, GRID_I, N_GRID)
    PD, PQ, TT = (np.zeros((N_GRID, N_GRID)) for _ in range(3))
    for i, iq in enumerate(Iq):
        a0 = None
        for jj in range(N_GRID - 1, -1, -1):          # from Id = 0 towards -I (warm start along the row, as the FE)
            r, a0 = M.point(Id[jj], iq, a0, npos=npos)
            PD[i, jj], PQ[i, jj], TT[i, jj] = r["psi_d"], r["psi_q"], r["T_dq"]
    return dict(Id=Id.tolist(), Iq=Iq.tolist(), psi_d=PD.tolist(), psi_q=PQ.tolist(), T=TT.tolist(), psi_m=float(psi_m),
                unknowns=int(M.nth * (len(M.re) - 2)), t=time.time() - t0)


# ---------------------------------------------------------------------------- batch
def _evals(folders):
    out = []
    for fo in folders:
        for f in sorted(glob.glob(join(fo, "evals", "*.json"))):
            out.append(f)
    return out


def _one(args):
    f, outdir, npos, mec_kw = args
    key = os.path.splitext(os.path.basename(f))[0]
    dst = join(outdir, "mec", key + ".json")
    if isfile(dst):
        return key, "done"
    try:
        E = json.load(open(f))
        sec = E.get("sec", {})
        x = E["x"]
        if not sec.get("ok_geom", False):
            res = dict(key=key, x=x, ok_geom=False)
        else:
            res = dict(key=key, x=x, ok_geom=True, src=f, mec=mec_maps(x, npos=npos, **mec_kw))
        np.savez_compressed(join(outdir, "img", key + ".npz"), img=design_image(x)) if res["ok_geom"] else None
        tmp = dst + ".tmp"
        json.dump(res, open(tmp, "w"))
        os.replace(tmp, dst)
        return key, "ok"
    except Exception:
        json.dump(dict(key=key, error=traceback.format_exc()), open(join(outdir, "err", key + ".json"), "w"))
        return key, "error"


def labels(folders, outdir, workers=1, npos=3, limit=None, mec_kw=None):
    from multiprocessing import Pool
    for d in ("mec", "img", "err"):
        os.makedirs(join(outdir, d), exist_ok=True)
    files = _evals(folders)
    if limit:
        rng = np.random.default_rng(0)
        files = list(rng.choice(files, size=min(limit, len(files)), replace=False))
    mec_kw = mec_kw or {k: v for k, v in MEC_DEFAULT.items() if k != "npos"}
    jobs = [(f, outdir, npos, mec_kw) for f in files]
    print(f"{len(jobs)} designs, {workers} workers", flush=True)
    t0, n = time.time(), 0
    with Pool(workers) as P:
        for key, st in P.imap_unordered(_one, jobs, chunksize=1):
            n += 1
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f} s (last {key}: {st})", flush=True)


def collect(outdir, out):
    keys, X, IMG, EP, EQ, ET, PM, FP, FQ, FT, has_fe = [], [], [], [], [], [], [], [], [], [], []
    from opt.nsga2 import NAMES
    for f in sorted(glob.glob(join(outdir, "mec", "*.json"))):
        R = json.load(open(f))
        if not R.get("ok_geom"):
            continue
        k = R["key"]
        keys.append(k)
        X.append([R["x"][n] for n in NAMES])
        IMG.append(np.load(join(outdir, "img", k + ".npz"))["img"])
        e = label_maps(R)
        EP.append(e["psi_d"]); EQ.append(e["psi_q"]); ET.append(e["T"]); PM.append(e["psi_m"])
        try:
            S = json.load(open(R["src"])).get("sec", {})
            ok = "psi_d" in S
        except Exception:
            ok = False
        has_fe.append(ok)
        z = np.full((N_GRID, N_GRID), np.nan)
        FP.append(S["psi_d"] if ok else z); FQ.append(S["psi_q"] if ok else z); FT.append(S["T"] if ok else z)
    np.savez_compressed(out + ".npz", keys=np.array(keys), X=np.array(X), images=np.array(IMG),
                        mec_psi_d=np.array(EP), mec_psi_q=np.array(EQ), mec_T=np.array(ET), mec_psi_m=np.array(PM),
                        fe_psi_d=np.array(FP), fe_psi_q=np.array(FQ), fe_T=np.array(FT), has_fe=np.array(has_fe),
                        Id=np.linspace(-GRID_I, 0, N_GRID), Iq=np.linspace(0, GRID_I, N_GRID))
    print(f"{len(keys)} designs, {int(np.sum(has_fe))} with FE maps -> {out}.npz")


def compare(npz, out=None):
    """MEC vs FE on the designs with FE maps: torque error over the map and rank agreement at |I| ~ I_lim"""
    from scipy.stats import spearmanr
    D = np.load(npz)
    hf = D["has_fe"]
    eT, fT = D["mec_T"][hf], D["fe_T"][hf]
    ep, fp = D["mec_psi_q"][hf], D["fe_psi_q"][hf]
    Id, Iq = D["Id"], D["Iq"]
    jd, iq = int(np.argmin(np.abs(Id + 180))), int(np.argmin(np.abs(Iq - 180)))     # (-180, 180) A: |I| 255 A ~ I_lim
    big = np.abs(fT) > 50
    rel = 100 * (eT / np.where(big, fT, np.nan) - 1)
    a, b = eT[:, iq, jd], fT[:, iq, jd]
    res = dict(n=int(hf.sum()), point_A=[float(Id[jd]), float(Iq[iq])],
               T_rel_pct_T50=dict(mean=float(np.nanmean(rel)), median_abs=float(np.nanmedian(np.abs(rel))),
                                  p95_abs=float(np.nanpercentile(np.abs(rel), 95))),
               T_lim_rel_pct=dict(mean=float(np.mean(100 * (a / b - 1))), p95_abs=float(np.percentile(np.abs(100 * (a / b - 1)), 95))),
               T_lim_spearman=float(spearmanr(a, b).correlation),
               psi_q_mae_mWb=float(1e3 * np.mean(np.abs(ep - fp))),
               per_design_T_lim_rel_pct=(100 * (a / b - 1)).tolist())
    out = out or npz.replace(".npz", "_mec_vs_fe.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_design")}, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
        ax[0].plot(b, a, ".", ms=4)
        m = [min(a.min(), b.min()), max(a.max(), b.max())]
        ax[0].plot(m, m, "k-", lw=.8)
        ax[0].set_xlabel(f"T FE at ({Id[jd]:.0f}, {Iq[iq]:.0f}) A [Nm]"); ax[0].set_ylabel("T MEC [Nm]")
        ax[0].set_title(f"Spearman {res['T_lim_spearman']:.3f}, n {res['n']}"); ax[0].grid(alpha=.3)
        ax[1].hist(rel[np.isfinite(rel)].ravel(), bins=60)
        ax[1].set_xlabel("T MEC / FE - 1 [%] (map points, T > 50 Nm)"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out.replace(".json", ".png"), dpi=120)
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("labels")
    a.add_argument("runs", nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=os.cpu_count())
    a.add_argument("--npos", type=int, default=3)
    a.add_argument("--limit", type=int, default=None, help="random subset (e.g. 50 for the first MEC vs FE check)")
    c = sub.add_parser("collect")
    c.add_argument("dir")
    c.add_argument("--out", required=True)
    k = sub.add_parser("compare")
    k.add_argument("npz")
    s = ap.parse_args()
    if s.cmd == "labels":
        labels(s.runs, s.out, s.workers, s.npos, s.limit)
    elif s.cmd == "collect":
        collect(s.dir, s.out)
    else:
        compare(s.npz)


if __name__ == "__main__":
    main()
