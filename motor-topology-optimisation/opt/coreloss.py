# -*- coding: utf-8 -*-
"""
Core-loss coefficients of one (Id, Iq) point on the sector FE (same model as src/femm_workflow.core_loss_coefficients):
Bertotti on the harmonics of the element B over one electrical period,
    P_fe(f) = a f + b f^2 + c f^1.5,   a = kh sum n B_n^2 V,  b = kc sum n^2 B_n^2 V,  c = ke sum n^1.5 B_n^1.5 V
(B_n peak amplitude of harmonic n of the fundamental f, V = element area x L x p, raw: no build factor).

Only one sixth of the period is solved (n6 rotor positions over 60 deg el). For q = 3 (60 deg el = 3 slots) a time
shift of T/6 equals a rotation of the whole field by W = 60 deg el / p: in the stator (mesh = wedge W replicated)
B(copy c, t + T/6) = R(W) B(copy c - 1, t); the rotor field (rotor frame) repeats every T/6.
"""
from __future__ import annotations

import numpy as np


def field_sixth(dq, Id, Iq, n6=6, A0=None):
    """rotor positions th_e = k * 60 deg / n6; returns list of (Bx, By) for all fixed elements and the solutions"""
    fe = dq.fe
    g = fe.geo
    out, A = [], A0
    for k in range(n6):
        te = k * (np.pi / 3) / n6
        ph = te / g.p - g.d0
        i = dq.currents(te, Id, Iq)
        sol = fe.solve(ph, i, None, A0=A)
        A = sol["A"]
        out.append((sol["Bx"][:fe.Tfix].copy(), sol["By"][:fe.Tfix].copy(), fe.torque(sol)))
    return out


def coefficients(dq, Id, Iq, kh, kc, ke, n6=6, return_parts=False):
    fe = dq.fe
    g = fe.geo
    st = g.stator
    nWe, nW, W = st.wedge
    Tst = len(st.tris)
    F = field_sixth(dq, Id, Iq, n6)
    Bx = np.array([f[0] for f in F])          # (n6, Tfix)
    By = np.array([f[1] for f in F])
    N = n6 * nW
    # ---------------- stator: full period from the wedge rotation ----------------
    sel_s = np.flatnonzero(fe.mtype[:Tst] == 1)
    j, c = sel_s % nWe, sel_s // nWe
    Xs = np.empty((N, len(sel_s)))
    Ys = np.empty((N, len(sel_s)))
    for m in range(nW):
        src = j + ((c - m) % nW) * nWe
        ang = m * W - g.S * (c - m < 0)                 # wrap-around across the periodic edge: B(x + S) = R(S) B(x)
        ca, sa = np.cos(ang), np.sin(ang)
        bx, by = Bx[:, src], By[:, src]
        Xs[m * n6:(m + 1) * n6] = ca * bx - sa * by
        Ys[m * n6:(m + 1) * n6] = sa * bx + ca * by
    # ---------------- rotor: periodic with T/6 ----------------
    sel_r = np.flatnonzero(fe.mtype == 2)
    Xr = np.tile(Bx[:, sel_r], (nW, 1))
    Yr = np.tile(By[:, sel_r], (nW, 1))
    res = {}
    for name, X, Y, sel in (("stator", Xs, Ys, sel_s), ("rotor", Xr, Yr, sel_r)):
        Fx = np.fft.rfft(X, axis=0) / N
        Fy = np.fft.rfft(Y, axis=0) / N
        Bh = 2 * np.sqrt(np.abs(Fx) ** 2 + np.abs(Fy) ** 2)            # peak amplitude per harmonic
        n = np.arange(Bh.shape[0], dtype=float)
        if N % 2 == 0:
            Bh[-1] /= 2
        vol = fe.area_fix[sel] * g.L * g.p
        res[name] = (kh * np.sum((n[:, None] * Bh ** 2) @ vol), kc * np.sum((n[:, None] ** 2 * Bh ** 2) @ vol),
                     ke * np.sum((n[:, None] ** 1.5 * Bh ** 1.5) @ vol))
    a = res["stator"][0] + res["rotor"][0]
    b = res["stator"][1] + res["rotor"][1]
    c_ = res["stator"][2] + res["rotor"][2]
    T = np.array([f[2] for f in F])
    if return_parts:
        return (a, b, c_), dict(res=res, T=T, Bx=Bx, By=By)
    return a, b, c_


def p_fe(abc, f):
    a, b, c = abc
    return a * f + b * f ** 2 + c * f ** 1.5
