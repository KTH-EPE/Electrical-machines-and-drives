# -*- coding: utf-8 -*-
"""
Constrained shape refinement with the meshed-MEC adjoint (to-do 6, 2026-12-15).

Why: the latent refinement PoC (mec/gpu_layer_bench.py + refine_verify.py) maximised torque only, from random dataset
rotors, through the VAE image round trip (+80-150 MPa at the bridges): magnet +12-25 %, stress up, nothing feasible.
Here the gradient goes to the exact CAD parameters of the rotor (families2 / opt.rotor_param, VU variant: posts,
bridges, fillets kept), starting from FEASIBLE designs (v2A, v2B, the FE-verified Pareto set of the warm FE search):

  x (rotor parameters, unit box) -> pockets -> rotor image -> meshed MEC (2 currents x 2 positions)
  dJ/dx = dJ/dimg (ONE adjoint solve) . dimg/dx (finite differences of the rasteriser: geometry only, no field solve)
  J = log T(-250, 250 A) - w log A_magnet          (torque per magnet; w = 1: torque per magnet, w = 0.5: torque first)
  stress: centrifugal FE (24 360 rpm, UCL calibration) and its finite-difference gradient, linearised constraint
  step: LP  max gJ.d  s.t.  sigma + gs.d <= 0.98 sigma_lim,  |d_i| <= delta,  0 <= x + d <= 1
  accept if the rotor builds, passes the rules and the FE stress, and the MEC J improved; else delta / 2.
Start and end design: full in-house FE chain (flux maps, demag, sizing IPOPT k_fe 1.7, WLTC) -> L, m_PM, E_WLTC.
MEC field solves per step: 1 forward + 1 adjoint (finite differences over the 22 rotor parameters would need 23).

    python -m mec.refine_constrained run results/refine_c --workers 40 --steps 12
    python -m mec.refine_constrained report results/refine_c
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import glob
import json
import sys
import time
import traceback
from multiprocessing import Pool
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
ROOT = dirname(dirname(abspath(__file__)))
OPS = [(-150.0, 150.0), (-250.0, 250.0)]
VAR = "VU"
H_FD = 0.01                       # finite-difference step in the unit box (geometry / stress only)
MARGIN = 0.98                     # stress target as a fraction of the limit in the linearised step


def starts():
    """feasible start designs: v2A, v2B (opt/designs) + FE-verified feasible designs of the warm FE search"""
    from topo import search_p as SP
    from opt.rotor_param import DEFAULTS
    out = []
    for f in sorted(glob.glob(join(ROOT, "opt", "designs", "KTH_IPMSM_v2*.json"))):
        x = dict(json.load(open(f))["x"])
        w_t, d_s = x.pop("w_t"), x.pop("d_s")
        q = {k: DEFAULTS[k] for k in ("r_c", "r_A", "r_E", "tiltE", "tiltA")}
        q.update(x)
        out.append(dict(name=os.path.basename(f)[11:-5], x=SP.to_x(VAR, q, w_t, d_s).tolist()))
    vf = join(ROOT, "topo", "out", "topo_search_fe_warm", "verify.json")
    if os.path.exists(vf):
        for i, v in enumerate(json.load(open(vf))):
            if v["ev"].get("cv", 1) == 0 and v["search"].get("var", VAR) == VAR:
                s = v["search"]
                out.append(dict(name=f"FEwarm_{i}", x=SP.to_x(VAR, s["q"], s["w_t"], s["d_s"]).tolist()))
    return out


class Design:
    """one rotor x (unit box, VU): geometry, image, magnet area, stress; caches by x"""
    def __init__(self):
        from topo import search_p as SP
        self.SP = SP
        self.sp = SP.space(VAR)
        self.rot = [i for i, (k, _, _) in enumerate(self.sp) if k not in ("w_t", "d_s")]

    def geo(self, x):
        from topo import families2 as F2
        from topo.core import image
        q, w_t, d_s = self.SP.to_q(VAR, x)
        pk, _ = F2.build_checked(q, VAR)
        return dict(pk=pk, img=image(pk, R_i=38e-3), w_t=w_t, d_s=d_s, A=self.mag_area(pk))

    @staticmethod
    def mag_area(pk):
        from topo.core import magnet_area
        return float(magnet_area(pk))

    @staticmethod
    def stress(g):
        from topo.core import section_pk
        s = section_pk(g["pk"], g["w_t"], g["d_s"], em=False)
        return (s["sigma_ucl_MPa"] if s["ok_geom"] else np.inf), s["ok_geom"]


def mec(layer, g):
    """MEC torque at OPS and dT_hi / dimg (one forward, one adjoint)"""
    img = np.asarray(g["img"], float)[None]          # legal image as it is: fractional boundary pixels keep T(x) smooth
                                                     # (clean_image would binarise them and make T(x) piecewise constant)
    psi = layer.forward(img, [(g["w_t"] * 1e-3, g["d_s"] * 1e-3)])
    i = np.array(OPS)
    T = 1.5 * 4 * (psi[0, :, 0] * i[:, 1] - psi[0, :, 1] * i[:, 0])
    gp = np.zeros_like(psi)
    k = len(OPS) - 1
    gp[0, k, 0] = 1.5 * 4 * i[k, 1]
    gp[0, k, 1] = -1.5 * 4 * i[k, 0]
    gimg = layer.backward(gp)[0]
    res = max(s_[4] for s_ in layer.saved)
    return T, gimg, res


def full_eval(g):
    from topo.core import section_pk, evaluate
    s = section_pk(g["pk"], g["w_t"], g["d_s"])
    if "psi_d" not in s:
        return dict(sigma=s.get("sigma_ucl_MPa"), ok_geom=s.get("ok_geom"))
    ev = evaluate(s)
    info = ev.get("info") or {}
    return dict(f=ev.get("f"), cv=ev.get("cv"), sigma=s.get("sigma_ucl_MPa"),
                info={k: info.get(k) for k in ("L", "m_mag", "m_em", "T_max", "t_acc", "eta_kpi", "viol", "n_b", "J_rated")})


def refine(args):
    name, x0, w, steps, out = args
    from scipy.optimize import linprog
    from mec.mec_layer import MECLayer
    from opt.evaluate import C
    t0 = time.time()
    D = Design()
    layer = MECLayer(ops=OPS, npos=2, R_i=38e-3)
    lim = C["sigma_lim"] / 1e6
    rec = dict(name=name, w=w, x0=list(x0), traj=[], n_mec_fwd=0, n_mec_adj=0)
    try:
        x = np.array(x0, float)
        g = D.geo(x)
        sig, _ = D.stress(g)
        T, gimg, res = mec(layer, g)
        rec["n_mec_fwd"] += 1; rec["n_mec_adj"] += 1
        J = np.log(T[-1]) - w * np.log(g["A"])
        rec["traj"].append(dict(step=0, T=T.tolist(), A=g["A"], sigma=sig, J=J, res=res, delta=None))
        rec["full0"] = full_eval(g)
        delta = 0.03
        for it in range(1, steps + 1):
            # finite differences of the geometry (image, magnet area) and of the FE stress w.r.t. the rotor parameters
            n = len(D.rot)
            gJ, gS = np.zeros(len(x)), np.zeros(len(x))
            for i in D.rot:
                for h in (H_FD, -H_FD):
                    xh = x.copy(); xh[i] = np.clip(xh[i] + h, 0, 1)
                    if xh[i] == x[i]:
                        continue
                    try:
                        gh = D.geo(xh)
                    except Exception:                                    # noqa: BLE001
                        continue
                    dx = xh[i] - x[i]
                    dimg = (np.asarray(gh["img"]) - np.asarray(g["img"])) / dx
                    dT = float(np.sum(gimg * dimg))                       # adjoint: dT_hi/dx_i
                    gJ[i] = dT / T[-1] - w * (gh["A"] - g["A"]) / dx / g["A"]
                    sh, okh = D.stress(gh)
                    gS[i] = (sh - sig) / dx if okh and np.isfinite(sh) else 0.0
                    break
            accepted = False
            while delta >= 0.004 and not accepted:
                bnd = [(max(-delta, -x[i]), min(delta, 1 - x[i])) if i in D.rot else (0, 0) for i in range(len(x))]
                A_ub = gS[None] if sig + 1e-9 > 0 else None
                r = linprog(-gJ, A_ub=A_ub, b_ub=[MARGIN * lim - sig] if A_ub is not None else None, bounds=bnd,
                            method="highs")
                if not r.success:                                         # stress already above the target: pure descent on sigma
                    r = linprog(gS, bounds=bnd, method="highs")
                d = r.x
                xn = np.clip(x + d, 0, 1)
                try:
                    gn = D.geo(xn)
                    sn, okn = D.stress(gn)
                except Exception:                                          # noqa: BLE001
                    sn, okn = np.inf, False
                if okn and sn <= lim:
                    Tn, gimn, resn = mec(layer, gn)
                    rec["n_mec_fwd"] += 1
                    Jn = np.log(Tn[-1]) - w * np.log(gn["A"])
                    if Jn > J:
                        x, g, sig, T, J, res = xn, gn, sn, Tn, Jn, resn
                        gimg = gimn
                        rec["n_mec_adj"] += 1                              # the adjoint of the accepted point is reused
                        accepted = True
                        delta = min(delta * 1.5, 0.06)
                        break
                delta /= 2
            rec["traj"].append(dict(step=it, T=T.tolist(), A=g["A"], sigma=sig, J=J, res=res, delta=delta,
                                    accepted=accepted, x=x.tolist()))
            print(f"{name} w={w} step {it}: T {T[-1]:.1f} Nm  A {g['A']:.1f} mm2  sigma {sig:.0f} MPa  "
                  f"J {J:.4f}  delta {delta:.4f}  {'ok' if accepted else 'stop'}", flush=True)
            if not accepted:
                break
        rec["x1"] = x.tolist()
        rec["full1"] = full_eval(g)
        from topo.core import to_json
        rec["pockets1"] = to_json(g["pk"])
    except Exception:
        rec["err"] = traceback.format_exc()[-1500:]
    rec["t"] = time.time() - t0
    json.dump(rec, open(join(out, f"{name}_w{w}.json"), "w"), default=float)
    return rec


def report(out):
    R = [json.load(open(f)) for f in sorted(glob.glob(join(out, "*_w*.json")))]
    lines = ["| start | w | steps | MEC T [Nm] | magnet [mm2] | sigma [MPa] | L [mm] | m_PM [kg] | E_WLTC [Wh/km] | "
             "eta_KPI [%] | cv | MEC fwd / adj |", "|" + "---|" * 12]
    fmt = lambda a, b, p=1: f"{a:.{p}f} -> {b:.{p}f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else f"{a} -> {b}"
    for r in R:
        if "err" in r:
            lines.append(f"| {r['name']} | {r['w']} | error | {r['err'][-120:]!r} |")
            continue
        acc = [s_ for s_ in r["traj"] if s_["step"] == 0 or s_.get("accepted")]
        t0, t1 = acc[0], acc[-1]
        f0, f1 = r["full0"], r["full1"]
        g = lambda e, k: (list(e.get("f") or []) + [None] * 3)[k]
        e0 = ((f0.get("info") or {}).get("eta_kpi") or 0) * 100
        e1 = ((f1.get("info") or {}).get("eta_kpi") or 0) * 100
        lines.append(f"| {r['name']} | {r['w']} | {sum(1 for s in r['traj'] if s.get('accepted'))} | "
                     f"{fmt(t0['T'][-1], t1['T'][-1])} | {fmt(t0['A'], t1['A'])} | {fmt(f0.get('sigma'), f1.get('sigma'), 0)} | "
                     f"{fmt(g(f0, 0), g(f1, 0))} | {fmt(g(f0, 1), g(f1, 1), 3)} | {fmt(g(f0, 2), g(f1, 2), 2)} | "
                     f"{fmt(e0, e1, 2)} | {fmt(f0.get('cv'), f1.get('cv'), 2)} | {r['n_mec_fwd']} / {r['n_mec_adj']} |")
    txt = "\n".join(lines)
    open(join(out, "summary.md"), "w").write(txt + "\n")
    print(txt)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "starts"])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--w", default="1.0,0.5")
    ap.add_argument("--only", default=None, help="comma list of start names")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "starts":
        for s in starts():
            print(s["name"], np.round(s["x"], 3).tolist())
        return
    if a.cmd == "report":
        report(a.out)
        return
    S = starts()
    if a.only:
        S = [s for s in S if s["name"] in a.only.split(",")]
    jobs = [(s["name"], s["x"], float(w), a.steps, a.out) for s in S for w in a.w.split(",")]
    print(f"{len(S)} start designs x {len(a.w.split(','))} weights = {len(jobs)} runs", flush=True)
    with Pool(min(a.workers, len(jobs))) as P:
        for r in P.imap_unordered(refine, jobs):
            print("done", r["name"], r["w"], "err" if "err" in r else "", f"{r['t']:.0f} s", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
