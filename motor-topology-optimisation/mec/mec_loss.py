# -*- coding: utf-8 -*-
"""
Iron loss from the meshed MEC (same Bertotti model as the FE core-loss coefficients, opt/coreloss.py):

    P_fe(f) = a f + b f^2 + c f^1.5,  a = kh sum n B_n^2 V,  b = kc sum n^2 B_n^2 V,  c = ke sum n^1.5 B_n^1.5 V

B_n: peak amplitude of harmonic n of the fundamental f of the cell flux density (both components), V = iron volume
of the cell (iron fraction x area x L) x 2p poles; raw, no build factor (k_fe 1.7 is applied in the sizing).

Only 60 deg el are solved (n6 rotor positions). Stator: a time shift of T/6 equals a rotation of the field by 60 deg el
= nth/3 cells, with the sign flip of the one-pole anti-periodic grid when a pole boundary is crossed, so the full period
of every stator cell follows from the n6 solutions. Rotor (cells moved back to the rotor frame): periodic with T/6.

    from mec.mec_loss import core_abc
    a, b, c = core_abc(M, Id, Iq, kh, kc, ke, n6=12)        # M: mec.pmsm_json.JsonPMSM (calibrated)
"""
from __future__ import annotations

import json
from os.path import join, dirname, abspath

import numpy as np

STEEL = join(dirname(dirname(abspath(__file__))), "data", "materials", "NO25.json")


def steel_coefficients(path=STEEL):
    s = json.load(open(path))["materials"]["NO25"]
    return float(s["core_loss_kh"]), float(s["core_loss_kc"]), float(s["core_loss_ke"])


def fields_sixth(M, Id, Iq, n6=12, a0=None):
    """B (radial-grid components, per cell) of n6 rotor positions over 60 deg el; rotor rows in the rotor frame"""
    from mec.homog import HomMBGRN
    step = M.nth // (3 * n6)
    if step * 3 * n6 != M.nth:
        raise ValueError("nth must be a multiple of 3 n6")
    rr = M.rotor_rows
    BX, BY, a = [], [], a0
    for k in range(n6):
        sh = k * step
        te = M.theta_e(sh)
        i_abc = np.array([Id * np.cos(te - q) - Iq * np.sin(te - q) for q in (0, 2 * np.pi / 3, -2 * np.pi / 3)])
        if M.seq < 0:
            i_abc = i_abc[[0, 2, 1]]
        P = M.problem(sh, M.layer_J(i_abc))
        m = HomMBGRN(P)
        s = m.solve(a0=a)
        a = s["a"]
        bx, by = m.B(a)
        bx, by = bx.reshape(P.ny, P.nx).copy(), by.reshape(P.ny, P.nx).copy()
        for B in (bx, by):                                  # rotor rows back to the rotor frame (anti-periodic roll)
            R = B[rr]
            if sh:
                R = np.roll(R, -sh, axis=1)
                R[:, -sh:] *= -1
            B[rr] = R
        BX.append(bx)
        BY.append(by)
    return np.array(BX), np.array(BY)                        # (n6, ny, nx)


def _bertotti(X, Y, vol, kh, kc, ke):
    """X, Y: (N samples over one period, cells); vol: (cells) -> a, b, c"""
    N = X.shape[0]
    Fx, Fy = np.fft.rfft(X, axis=0) / N, np.fft.rfft(Y, axis=0) / N
    Bh = 2 * np.sqrt(np.abs(Fx) ** 2 + np.abs(Fy) ** 2)
    if N % 2 == 0:
        Bh[-1] /= 2
    n = np.arange(Bh.shape[0], dtype=float)
    return (kh * np.sum((n[:, None] * Bh ** 2) @ vol), kc * np.sum((n[:, None] ** 2 * Bh ** 2) @ vol),
            ke * np.sum((n[:, None] ** 1.5 * Bh ** 1.5) @ vol))


def core_abc(M, Id, Iq, kh=None, kc=None, ke=None, n6=12, parts=False):
    if kh is None:
        kh, kc, ke = steel_coefficients()
    BX, BY = fields_sixth(M, Id, Iq, n6)
    n6_, ny, nx = BX.shape
    sh60 = nx // 3                                           # 60 deg el in cells (one pole = 180 deg el)
    f_iron = M.f0                                            # iron fraction per cell (rotor at shift 0 = rotor frame)
    area = M.cell_area()
    vol = f_iron * area * M.la * 2 * M.p
    st = M.st_cells & (f_iron > 0)
    ro = np.zeros_like(st)
    ro[M.rotor_rows] = True
    ro &= f_iron > 0
    # stator: sixth m of the period = field shifted by m x 60 deg el (sign flip per pole crossing)
    Xs, Ys = [], []
    j = np.arange(nx)
    for m in range(6):
        src = j - m * sh60
        sgn = np.where(src < 0, -1.0, 1.0) * np.where(src < -nx, -1.0, 1.0)
        src = np.mod(src, nx)
        Xs.append(BX[:, :, src] * sgn)
        Ys.append(BY[:, :, src] * sgn)
    Xs, Ys = np.concatenate(Xs), np.concatenate(Ys)          # (6 n6, ny, nx)
    res = {}
    res["stator"] = _bertotti(Xs[:, st], Ys[:, st], vol[st], kh, kc, ke)
    Xr, Yr = np.tile(BX[:, ro], (6, 1)), np.tile(BY[:, ro], (6, 1))
    res["rotor"] = _bertotti(Xr, Yr, vol[ro], kh, kc, ke)
    abc = tuple(res["stator"][k] + res["rotor"][k] for k in range(3))
    return (abc, res) if parts else abc


def core_grid(M, core_Id=(-240.0, -120.0, 0.0), core_Iq=(15.0, 60.0, 120.0), n6=12):
    """coefficients on the coarse grid of opt.evaluate (C['core_Id'], C['core_Iq']): [len(Iq), len(Id), 3]"""
    kh, kc, ke = steel_coefficients()
    CA = np.zeros((len(core_Iq), len(core_Id), 3))
    for i, iq in enumerate(core_Iq):
        for j, id_ in enumerate(core_Id):
            CA[i, j] = core_abc(M, id_, iq, kh, kc, ke, n6)
    return CA
