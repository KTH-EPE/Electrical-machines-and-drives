# -*- coding: utf-8 -*-
"""
FE verification of the latent refinement PoC (mec/gpu_layer_bench.py, option B): the decoded designs before (x0) and
after (x1) the MEC-gradient steps go through the search pipeline (topo.legalise -> fillet 1 mm -> centrifugal stress
at 24 360 rpm) and the in-house FE at the refinement operating points (V0 stator, same as the GPU layer), plus the
MEC of the clean decoded image and of the legal image. Full sizing (opt.evaluate via topo.core.evaluate) with --full.

    python -m mec.refine_verify topo/out/mec_gpu/layer/refine_images.npz --out topo/out/mec_gpu/refine_verify
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from multiprocessing import Pool

import numpy as np

OPS = [(-150.0, 150.0), (-250.0, 250.0)]
FULL = False


def one(args):
    j, tag, im = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from topo.legalise import legalise
    from topo.fillet import fillet_pockets
    from topo.core import section_pk, to_json, image, C
    from opt.evaluate import _fe
    out = dict(j=j, tag=tag)
    t0 = time.time()
    try:
        pk, info = legalise(im)
        out["legal_ok"] = bool(pk is not None and info.get("ok"))
        out["legal"] = {k: info.get(k) for k in ("magnets", "end_voids", "barriers")} if info else None
        if not out["legal_ok"]:
            out["viol"] = (info or {}).get("viol")
            return out
        pk, _ = fillet_pockets(pk, 1.0)
        out["pockets"] = to_json(pk)
        sec = section_pk(pk, em=False)
        out["ok_geom"] = sec["ok_geom"]
        out["geom_viol"] = {k: float(v) for k, v in sec["geom_viol"].items() if v > 0}
        out["sigma_MPa"] = sec.get("sigma_ucl_MPa")
        out["sigma_ok"] = None if out["sigma_MPa"] is None else bool(out["sigma_MPa"] * 1e6 <= C["sigma_lim"])
        out["magnet_area_mm2"] = sec.get("magnet_area_mm2")
        _, fe, dq = _fe(pk)
        out["T_fe"] = [float(dq.point(i_d, i_q)[0]["T"]) for i_d, i_q in OPS]
        out["img_legal"] = image(pk, R_i=38e-3).tolist()
        if FULL and sec["ok_geom"]:
            from topo.core import evaluate
            s2 = section_pk(pk)
            if "psi_d" in s2:
                ev = evaluate(s2)
                out["full"] = dict(f=ev.get("f"), cv=ev.get("cv"),
                                   viol=(ev.get("info") or {}).get("viol"), T_max=(ev.get("info") or {}).get("T_max"))
    except Exception:
        out["err"] = traceback.format_exc()[-600:]
    out["t"] = time.time() - t0
    return out


def mec_T(imgs):
    """MEC torque at OPS (CPU layer, V0 stator) for a list of images [n, 3, 64, 64]"""
    from mec.mec_layer import MECLayer
    from mec.mec_layer_gpu import clean_image_np
    L = MECLayer(ops=OPS, npos=2, R_i=38e-3)
    psi = L.forward(clean_image_np(np.asarray(imgs, float)))
    i = np.array(OPS)
    return 1.5 * 4 * (psi[..., 0] * i[:, 1] - psi[..., 1] * i[:, 0]), max(s[4] for s in L.saved)


def main():
    global FULL
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default="topo/out/mec_gpu/refine_verify")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    FULL = a.full
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.npz)
    x0, x1, Ttraj = d["x0"].astype(float), d["x1"].astype(float), d["T"]
    n = len(x0)
    jobs = [(j, "x0", x0[j]) for j in range(n)] + [(j, "x1", x1[j]) for j in range(n)]
    with Pool(a.workers) as P:
        R = P.map(one, jobs)
    # MEC of the decoded (clean) images and of the legal images
    T_dec0, r0 = mec_T(x0)
    T_dec1, r1 = mec_T(x1)
    rows = {(r["j"], r["tag"]): r for r in R}
    leg = [(k, np.array(r["img_legal"])) for k, r in rows.items() if "img_legal" in r]
    T_leg = {}
    if leg:
        T, _ = mec_T(np.array([im for _, im in leg]))
        T_leg = {k: T[i].tolist() for i, (k, _) in enumerate(leg)}
    table = []
    for j in range(n):
        a0, a1 = rows[(j, "x0")], rows[(j, "x1")]
        table.append(dict(j=j, T_mec_dec=[T_dec0[j].tolist(), T_dec1[j].tolist()],
                          T_mec_legal=[T_leg.get((j, "x0")), T_leg.get((j, "x1"))],
                          T_fe=[a0.get("T_fe"), a1.get("T_fe")], legal=[a0.get("legal_ok"), a1.get("legal_ok")],
                          sigma=[a0.get("sigma_MPa"), a1.get("sigma_MPa")], sigma_ok=[a0.get("sigma_ok"), a1.get("sigma_ok")],
                          mag=[a0.get("magnet_area_mm2"), a1.get("magnet_area_mm2")],
                          geom_viol=[a0.get("geom_viol"), a1.get("geom_viol")],
                          full=[a0.get("full"), a1.get("full")], err=[a0.get("err"), a1.get("err")]))
    for r in R:
        r.pop("img_legal", None)
    json.dump(dict(ops=OPS, rows=table, raw=R, mec_res=[r0, r1]), open(os.path.join(a.out, "verify.json"), "w"),
              default=float, indent=1)
    # summary at the refinement point (last op)
    k = len(OPS) - 1
    print(f"{'j':>3} {'MEC dec 0->1':>16} {'MEC legal 0->1':>18} {'FE 0->1':>18} {'FE gain':>8} {'sigma 0->1 MPa':>16} "
          f"{'magnet mm2 0->1':>16}")
    gains, both = [], 0
    for t in table:
        fe0, fe1 = t["T_fe"]
        ml0, ml1 = t["T_mec_legal"]
        g = None
        if fe0 and fe1:
            g = (fe1[k] / max(fe0[k], 1e-3) - 1) * 100
            gains.append(g)
            both += 1
        f = lambda v: "   -  " if v is None else f"{v:6.1f}"
        print(f"{t['j']:3d} {f(t['T_mec_dec'][0][k])}->{f(t['T_mec_dec'][1][k])} "
              f"{f(None if ml0 is None else ml0[k])}->{f(None if ml1 is None else ml1[k])} "
              f"{f(None if fe0 is None else fe0[k])}->{f(None if fe1 is None else fe1[k])} "
              f"{'' if g is None else f'{g:+7.1f}%':>8} {f(t['sigma'][0])}->{f(t['sigma'][1])} "
              f"{f(t['mag'][0])}->{f(t['mag'][1])}  legal {t['legal']} stress_ok {t['sigma_ok']}")
    if gains:
        g = np.array(gains)
        print(f"FE torque gain at {OPS[k]} A: median {np.median(g):+.1f} %, improved {(g > 0).sum()}/{len(g)} "
              f"(designs legal before and after: {both}/{n})")
    print(f"MEC residual max (decoded x0 / x1): {r0:.1e} / {r1:.1e}")


if __name__ == "__main__":
    main()
