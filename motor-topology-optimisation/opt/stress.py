# -*- coding: utf-8 -*-
"""
Centrifugal plane-stress FE of one rotor pole (cyclic symmetry), linear elastic, first-order triangles.

Steel = rotor annulus Rri..Rr minus all pockets (magnets + voids). Magnets are not bonded: each magnet's
centrifugal force rho_m A_m w^2 r_c (per unit depth) is applied as a uniform line load on the steel along its
outer long side, in the radial direction of the magnet centroid (worst case, no glue / no friction).
Inner bore free (no shaft fit). Cyclic BC: u(theta + S) = R(S) u(theta); one tangential dof fixed on the d-axis.
Pockets in the pole frame (d-axis on +x, mm), as in geom.py: [("magnet"|"void", poly, ang), ...].
Peak von Mises from area-weighted nodal averages (the calibration against UCL absorbs the CST bias).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from matplotlib.path import Path

from .pslg import PSLG

MM = 1e-3


def _densify(P, h, closed=True):
    P = np.asarray(P, complex)
    if closed:
        P = np.r_[P, P[:1]]
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(abs(b - a) / h)))
        out += list(a + (b - a) * np.arange(1, n + 1) / n)
    return np.array(out)


def rotor_stress(pockets, Rr, Rri, p, rpm, E=185e9, nu=0.3, rho=7650.0, rho_m=7500.0,
                 h_pocket=0.10, h_out=0.25, h_in=1.5, q=30.0, return_mesh=False, magnets="load", E_m=160e9, nu_m=0.24):
    """magnets='load': unbonded, force on the outer long side; 'bonded': magnets meshed and tied to the steel."""
    """Rr, Rri in mm. Returns dict(vm_max [Pa], where (x, y mm), u_r_max [m], ...)."""
    S = 2 * np.pi / (2 * p)                 # one pole
    a0 = -S / 2
    w = rpm * 2 * np.pi / 60
    h_of_r = lambda r: np.interp(r, [Rri * MM, Rr * MM], [h_in * MM, h_out * MM])
    ps = PSLG(h_of_r)
    n_o = int(np.ceil(S * Rr / h_out))
    ps.add(Rr * MM * np.exp(1j * (a0 + S * np.linspace(0, 1, n_o + 1))), refine=False)
    n_i = int(np.ceil(S * Rri / h_in))
    ps.add(Rri * MM * np.exp(1j * (a0 + S * np.linspace(0, 1, n_i + 1))), refine=False)
    for ang in (a0, a0 + S):
        ps.add(np.array([Rri, Rr]) * MM * np.exp(1j * ang), refine=True)
    polys = []
    for kind, P, mang in pockets:
        P = np.asarray(P, complex)
        ps.add(_densify(P, h_pocket) * MM, refine=False)
        polys.append((kind, P * MM, mang))
    V, T = ps.mesh(q=q)
    zc = V[T].mean(1) @ np.array([1, 1j])
    steel = np.ones(len(T), bool)
    ismag = np.zeros(len(T), bool)
    for kind, P, _ in polys:
        ins = Path(np.c_[P.real, P.imag]).contains_points(np.c_[zc.real, zc.imag])
        if kind == "magnet" and magnets == "bonded":
            ismag |= ins
        else:
            steel &= ~ins
    T = T[steel]
    ismag = ismag[steel]
    used = np.unique(T)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    V, T = V[used], remap[T]
    N = len(V)
    x, y = V[:, 0], V[:, 1]
    # ---------------- stiffness (CST, plane stress) ----------------
    X, Y = x[T], y[T]
    b = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], 1)
    c = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], 1)
    A2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    s = np.sign(A2)
    b, c, A = b * s[:, None], c * s[:, None], 0.5 * np.abs(A2)
    nT = len(T)
    Bm = np.zeros((nT, 3, 6))
    Bm[:, 0, 0::2] = b
    Bm[:, 1, 1::2] = c
    Bm[:, 2, 0::2] = c
    Bm[:, 2, 1::2] = b
    Bm /= (2 * A)[:, None, None]
    Dmat = lambda E_, n_: E_ / (1 - n_ ** 2) * np.array([[1, n_, 0], [n_, 1, 0], [0, 0, (1 - n_) / 2]])
    D = np.where(ismag[:, None, None], Dmat(E_m, nu_m)[None], Dmat(E, nu)[None])
    Ke = np.einsum("tki,tkl,tlj->tij", Bm, D, Bm) * A[:, None, None]
    dofs = np.empty((nT, 6), int)
    dofs[:, 0::2] = 2 * T
    dofs[:, 1::2] = 2 * T + 1
    K = sp.csr_matrix((Ke.reshape(-1), (np.repeat(dofs, 6, 1).reshape(-1), np.tile(dofs, (1, 6)).reshape(-1))),
                      shape=(2 * N, 2 * N))
    # ---------------- loads ----------------
    f = np.zeros(2 * N)
    fb = np.where(ismag, rho_m, rho) * w ** 2 * A / 3                                  # body force rho w^2 (x, y), lumped
    for k in range(3):
        np.add.at(f, 2 * T[:, k], fb * X[:, k])
        np.add.at(f, 2 * T[:, k] + 1, fb * Y[:, k])
    zV = x + 1j * y
    m_total = 0.0
    for kind, P, _ in polys:
        if kind != "magnet" or magnets == "bonded":
            continue
        Am = 0.5 * abs(np.sum(P.real * np.roll(P.imag, -1) - np.roll(P.real, -1) * P.imag))
        zcm = np.mean(P)
        er = zcm / abs(zcm)
        F = rho_m * Am * w ** 2 * abs(zcm)                     # N per m depth
        m_total += rho_m * Am
        # outer long side: of the two longest edges, the one further out along e_r
        E_ = [(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
        E_.sort(key=lambda e: -abs(e[1] - e[0]))
        e = max(E_[:2], key=lambda e: ((e[0] + e[1]) / 2 * np.conj(er)).real)
        p0, p1 = e
        Le = abs(p1 - p0)
        tdir = (p1 - p0) / Le
        dist = np.abs(((zV - p0) * np.conj(tdir)).imag)
        tpar = ((zV - p0) * np.conj(tdir)).real
        on = np.flatnonzero((dist < 1e-8) & (tpar > -1e-9) & (tpar < Le + 1e-9))
        on = on[np.argsort(tpar[on])]
        q_line = F / Le
        for i, j in zip(on[:-1], on[1:]):
            l = tpar[j] - tpar[i]
            for n_ in (i, j):
                f[2 * n_] += q_line * l / 2 * er.real
                f[2 * n_ + 1] += q_line * l / 2 * er.imag
    # ---------------- cyclic constraint ----------------
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    m0 = np.flatnonzero(np.abs(th - a0) < 1e-7)
    m1 = np.flatnonzero(np.abs(th - (a0 + S)) < 1e-7)
    m0, m1 = m0[np.argsort(r[m0])], m1[np.argsort(r[m1])]
    assert len(m0) == len(m1) and np.allclose(r[m0], r[m1], atol=1e-9), "cyclic edges do not match"
    cS, sS = np.cos(S), np.sin(S)
    keep = np.ones(2 * N, bool)
    keep[2 * m1] = keep[2 * m1 + 1] = False
    # d-axis node on the bore: u_y = 0 (removes the rigid rotation)
    dn = np.flatnonzero((np.abs(y) < 1e-9) & (np.abs(r - Rri * MM) < 1e-9))
    if len(dn) == 0:
        dn = [np.argmin(np.abs(y) + np.abs(r - Rri * MM))]
    keep[2 * dn[0] + 1] = False
    red = np.flatnonzero(keep)
    col = -np.ones(2 * N, int)
    col[red] = np.arange(len(red))
    rows, cols, vals = list(red), list(col[red]), [1.0] * len(red)
    for a, bb in zip(m0, m1):                                   # u_b = R u_a
        for (dr, dc, v) in ((2 * bb, 2 * a, cS), (2 * bb, 2 * a + 1, -sS), (2 * bb + 1, 2 * a, sS),
                            (2 * bb + 1, 2 * a + 1, cS)):
            rows.append(dr); cols.append(col[dc]); vals.append(v)
    Tm = sp.csr_matrix((vals, (rows, cols)), shape=(2 * N, len(red)))
    Kr = (Tm.T @ K @ Tm).tocsc()
    u = Tm @ spsolve(Kr, Tm.T @ f)
    # ---------------- stress ----------------
    ue = u[dofs]
    sig = np.einsum("tkl,tlj,tj->tk", D, Bm, ue)
    sig[ismag] = 0.0                                                # report steel only
    A_st = np.where(ismag, 0.0, A)
    vm_e = np.sqrt(sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3 * sig[:, 2] ** 2)
    wsum = np.bincount(T.reshape(-1), weights=np.repeat(A_st, 3), minlength=N) + 1e-30
    sn = np.stack([np.bincount(T.reshape(-1), weights=np.repeat(sig[:, k] * A_st, 3), minlength=N) / wsum
                   for k in range(3)], 1)
    vm_n = np.sqrt(sn[:, 0] ** 2 - sn[:, 0] * sn[:, 1] + sn[:, 1] ** 2 + 3 * sn[:, 2] ** 2)
    i = int(np.argmax(vm_n))
    ur = (u[0::2] * x + u[1::2] * y) / np.maximum(r, 1e-12)
    out = dict(vm_max=float(vm_n[i]), where_mm=(x[i] / MM, y[i] / MM), vm_elem_max=float(vm_e.max()),
               ur_max=float(ur.max()), n_nodes=N, magnet_kg_per_m=m_total)
    if return_mesh:
        out.update(V=V, T=T, vm_n=vm_n, u=u)
    return out
