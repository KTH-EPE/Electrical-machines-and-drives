# -*- coding: utf-8 -*-
"""
Three-tier MEC, tier 2: per-element calibration of the lumped MEC (mec/lumped.py) from a few meshed-MEC solutions.

The meshed MEC (HomMBGRN, mec/pmsm_json.py) gives the vector potential A on the grid; the flux through any cut between two
points is la (A(p2) - A(p1)) (2-D), so the flux of every lumped element can be read from the meshed solution without
integration paths: bridges (cut across the neck through the saddle, air to air), magnets (cut across the magnet) and
stator teeth (cut across the tooth body between the two slot centres). The lumped element factors (per bridge, per magnet
class, gap, leakage, rotor, tooth, yoke, slot leakage) are fitted so that the lumped element fluxes match the meshed ones at
a few operating points and rotor positions (more residuals than parameters; log-factors with a weak pull to 1).

    from mec.tier2 import samples, calibrate
    S = samples(M, pts)              # meshed solutions (M: calibrated JsonPMSM)
    sol = calibrate(L, M, S)         # L: LumpedMEC (tier 1 graph with cut lines); sets the factors in L
"""
from __future__ import annotations

import time

import numpy as np

from mec.homog import HomMBGRN

PTS_DEFAULT = ((0.0, 0.0), (-250.0, 5.0), (0.0, 250.0), (-170.0, 180.0), (-300.0, 400.0))


def _iabc(M, Id, Iq, te):
    q = 2 * np.pi / 3
    i = np.array([Id * np.cos(te - a) - Iq * np.sin(te - a) for a in (0, q, -q)])
    return i[[0, 2, 1]] if M.seq < 0 else i


def samples(M, pts=PTS_DEFAULT, ks=(0, 1), verbose=True):
    """meshed solutions at the points (Id, Iq) and rotor positions k x 10 deg el: list of dicts with A on the vertices"""
    out, t0, a = [], time.time(), None
    step = M.nth // 18
    for Id, Iq in pts:
        for k in ks:
            sh = k * step
            te = M.theta_e(sh)
            i_abc = _iabc(M, Id, Iq, te)
            m = HomMBGRN(M.problem(sh, M.layer_J(i_abc)))
            s = m.solve(a0=a)
            a = s["a"]
            out.append(dict(Id=Id, Iq=Iq, k=k, sh=sh, te=te, i_abc=i_abc, Af=m.V.full(a)))
    if verbose:
        print(f"  tier 2: {len(out)} meshed solutions, {time.time() - t0:.0f} s", flush=True)
    return out


def A_at(M, Af, x, y, sh=0, rotor=True):
    """A at the point (x, y) [m] of the pole frame (rotor frame if rotor, turned by sh cells) from the vertex array"""
    r, th = np.hypot(x, y), np.mod(np.arctan2(y, x), 2 * np.pi)
    if rotor:
        th = th + sh * M.dth
    k = np.floor(th / M.tau)
    th = th - k * M.tau
    sg = (-1.0) ** k
    fi = np.interp(r, M.re, np.arange(len(M.re)))
    fj = th / M.dth
    i0, j0 = int(np.clip(np.floor(fi), 0, len(M.re) - 2)), int(np.clip(np.floor(fj), 0, M.nth - 1))
    u, v = fi - i0, fj - j0
    A = ((1 - u) * (1 - v) * Af[i0, j0] + (1 - u) * v * Af[i0, j0 + 1] + u * (1 - v) * Af[i0 + 1, j0]
         + u * v * Af[i0 + 1, j0 + 1])
    return sg * A


def meshed_fluxes(M, G, S):
    """per sample: fluxes of the bridge / magnet edges (cut lines) and of the stator teeth"""
    st = G.info["stator"]
    r_m = M.R_si + st["depth"] / 2
    pitch = 2 * np.pi / M.Zs
    E = [n for n, e in enumerate(G.edges) if e["kind"] in ("bridge", "magnet") and "cut" in e]
    out = []
    for s in S:
        fe = np.full(len(G.edges), np.nan)
        for n in E:
            (x1, y1), (x2, y2) = G.edges[n]["cut"]
            fe[n] = M.la * (A_at(M, s["Af"], x2, y2, s["sh"]) - A_at(M, s["Af"], x1, y1, s["sh"]))
        ft = np.array([M.la * (A_at(M, s["Af"], r_m * np.cos((k + 0.5) * pitch), r_m * np.sin((k + 0.5) * pitch), rotor=False)
                               - A_at(M, s["Af"], r_m * np.cos((k - 0.5) * pitch), r_m * np.sin((k - 0.5) * pitch), rotor=False))
                       for k in range(M.spp)])
        out.append((fe, ft))
    return out


def lumped_fluxes(L, M, S):
    out, U = [], None
    for s in S:
        U, ph, it, r = L.solve(s["sh"] * M.dth, s["i_abc"], U)
        if r > 1e-7:
            U, ph, it, r = L.solve(s["sh"] * M.dth, s["i_abc"], None)
        out.append((L.edge_flux(U, s["i_abc"]), ph))
    return out


PARAM_CLASSES = ("gap", "leak", "rotor", "tooth", "yoke", "slot", "magnet")


def calibrate(L, M, S, classes=PARAM_CLASSES, per_bridge=True, reg=0.05, verbose=True):
    """fit the element factors of L to the meshed element fluxes of the samples S (L.c per class, edge 'cf' per bridge)"""
    from scipy.optimize import least_squares
    G = L.G
    ref = meshed_fluxes(M, G, S)
    br = [n for n, e in enumerate(G.edges) if e["kind"] == "bridge" and "cut" in e] if per_bridge else []
    mg = [n for n, e in enumerate(G.edges) if e["kind"] == "magnet" and "cut" in e]
    # sign per element (lumped orientation vs cut orientation) and scale per class, from the reference itself
    lum0 = lumped_fluxes(L, M, S)
    def sgn(idx_l, idx_m):
        a = np.array([l[0][idx_l] for l in lum0]); b = np.array([m[0][idx_m] for m in ref])
        return 1.0 if np.sum(a * b) >= 0 else -1.0
    s_e = {n: sgn(n, n) for n in br + mg}
    a_t = np.array([l[1] for l in lum0]); b_t = np.array([m[1] for m in ref])
    s_t = 1.0 if np.sum(a_t * b_t) >= 0 else -1.0
    sc_b = np.sqrt(np.mean([m[0][n] ** 2 for m in ref for n in br])) if br else 1.0
    sc_m = np.sqrt(np.mean([m[0][n] ** 2 for m in ref for n in mg])) if mg else 1.0
    sc_t = np.sqrt(np.mean(b_t ** 2))
    names = list(classes) + [f"bridge{n}" for n in br]

    def setx(x):
        f = np.exp(x)
        for k, v in zip(classes, f[:len(classes)]):
            L.c[k] = float(v)
        for n, v in zip(br, f[len(classes):]):
            G.edges[n]["cf"] = float(v)

    def res(x):
        setx(x)
        lum = lumped_fluxes(L, M, S)
        r = []
        for (fl, tl), (fm, tm) in zip(lum, ref):
            r += [(s_e[n] * fl[n] - fm[n]) / sc_b for n in br]
            r += [(s_e[n] * fl[n] - fm[n]) / sc_m for n in mg]
            r += list((s_t * tl - tm) / sc_t)
        return np.r_[r, reg * x]

    t0 = time.time()
    x0 = np.zeros(len(names))
    r0 = res(x0)
    sol = least_squares(res, x0, bounds=(np.log(0.25), np.log(4.0)), diff_step=1e-3, xtol=1e-6, ftol=1e-8)
    setx(sol.x)
    L.calibrate()
    if verbose:
        n_ = len(r0) - len(names)
        print(f"  tier-2 calibration: {len(names)} factors, {n_} flux residuals, rms {np.sqrt(np.mean(r0[:n_] ** 2)):.3f} -> "
              f"{np.sqrt(np.mean(sol.fun[:n_] ** 2)):.3f} (per class scale), {sol.nfev} evaluations, {time.time() - t0:.0f} s")
        print("   " + ", ".join(f"{k} {np.exp(v):.2f}" for k, v in zip(names, sol.x)))
    return dict(sol=sol, names=names, x=sol.x, rms0=float(np.sqrt(np.mean(r0[:len(r0) - len(names)] ** 2))),
                rms=float(np.sqrt(np.mean(sol.fun[:len(r0) - len(names)] ** 2))))
