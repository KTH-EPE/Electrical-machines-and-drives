# -*- coding: utf-8 -*-
"""
Iron loss from one sixth of the electrical period (PMMachine.sixth), per region and with two loss models.

Waveforms (as opt/coreloss.py)
    stator: the mesh is a 60 deg el wedge replicated nW times; a time shift of T/6 maps copy c - 1 onto copy c
            turned by W:  B(copy c, t + T/6) = R(W) B(copy c - 1, t)  (wrap-around across the periodic edge: - S)
    rotor : rotor frame, periodic with T/6.
    DFT over the full period -> components at n f_e, peak amplitudes Bx_n, By_n (and |B|_n = sqrt(Bx_n^2 + By_n^2)).

Models (raw, no build factor; multiply by k_fe = 1.7 for efficiency maps - CLAUDE.md rule 2)
    bertotti   kh n f B_n^2 + kc (n f B_n)^2 + ke (n f B_n)^1.5 with B_n = |B|_n   (= opt/coreloss.py = FEMM pipeline)
    table      rho P_table(n f, B_n) per component x, y: measured NO25 sinusoidal loss (losstable.py, copied from
               IM/imdq) - no Steinmetz/Bertotti fit, hysteresis per harmonic from the datasheet
Regions: stator teeth / stator yoke (slot-bottom radius), rotor ribs (within 'rib' mm of the rotor surface, the
bridges) / rotor core.
"""
from __future__ import annotations

import numpy as np


def _waveforms(mach, sols):
    fe, g = mach.fe, mach.geo
    st = g.stator
    nWe, nW, W = st.wedge
    Tst = len(st.tris)
    n6 = len(sols)
    Bx = np.array([s["Bx"][:fe.Tfix] for s in sols])
    By = np.array([s["By"][:fe.Tfix] for s in sols])
    N = n6 * nW
    sel_s = np.flatnonzero(fe.mtype[:Tst] == 1)
    j, c = sel_s % nWe, sel_s // nWe
    Xs = np.empty((N, len(sel_s)))
    Ys = np.empty((N, len(sel_s)))
    for m in range(nW):
        src = j + ((c - m) % nW) * nWe
        ang = m * W - g.S * (c - m < 0)
        ca, sa = np.cos(ang), np.sin(ang)
        bx, by = Bx[:, src], By[:, src]
        Xs[m * n6:(m + 1) * n6] = ca * bx - sa * by
        Ys[m * n6:(m + 1) * n6] = sa * bx + ca * by
    sel_r = np.flatnonzero(fe.mtype == 2)
    Xr = np.tile(Bx[:, sel_r], (nW, 1))
    Yr = np.tile(By[:, sel_r], (nW, 1))
    return (sel_s, Xs, Ys), (sel_r, Xr, Yr), N


def _amps(X, N):
    F = np.fft.rfft(X, axis=0) / N
    A = 2 * np.abs(F)
    A[0] /= 2
    if N % 2 == 0:
        A[-1] /= 2
    return A                                          # (n_harm, n_elem) peak amplitude (n = 0: mean value)


def regions(mach, rib_mm=1.5):
    fe, g = mach.fe, mach.geo
    st = g.stator
    cen = np.r_[st.nodes[st.tris].mean(1), g.rotor.nodes[g.rotor.tris].mean(1)]
    r = np.hypot(cen[:, 0], cen[:, 1])
    coil = st.cond >= 0
    r_sb = np.hypot(*st.nodes[st.tris[coil]].reshape(-1, 2).T).max()
    reg = np.full(fe.Tfix, "", object)
    s = fe.mtype == 1
    reg[s] = np.where(r[s] > r_sb, "stator yoke", "stator teeth")
    rr = fe.mtype == 2
    reg[rr] = np.where(r[rr] > g.info["Rr"] - rib_mm * 1e-3, "rotor ribs", "rotor core")
    return reg


def iron_loss(mach, sols, f_e, kh, kc, ke=0.0, table=None, rib_mm=1.5):
    """returns {region: {model: W}} and totals, whole machine, raw (k_fe 1). f_e electrical frequency [Hz]."""
    fe, g = mach.fe, mach.geo
    reg = regions(mach, rib_mm)
    (ss, Xs, Ys), (sr, Xr, Yr), N = _waveforms(mach, sols)
    out = {}
    for sel, X, Y in ((ss, Xs, Ys), (sr, Xr, Yr)):
        ax, ay = _amps(X, N)[1:], _amps(Y, N)[1:]
        ab = np.sqrt(ax ** 2 + ay ** 2)
        f = (np.arange(1, ax.shape[0] + 1) * f_e)[:, None]
        vol = fe.area_fix[sel] * g.L * g.p
        bert = lambda B: kh * f * B ** 2 + kc * (f * B) ** 2 + ke * (f * B) ** 1.5
        dens = dict(bertotti=bert(ab).sum(0))          # (per component x, y gives the same for ke = 0)
        if table is not None:
            dens["table"] = (table(f, ax) + table(f, ay)).sum(0)
        for name in np.unique(reg[sel]):
            k = reg[sel] == name
            out[name] = {m: float(d[k] @ vol[k]) for m, d in dens.items()}
    models = list(next(iter(out.values())).keys())
    out["total"] = {m: sum(v[m] for kk, v in out.items() if kk != "total") for m in models}
    return out
