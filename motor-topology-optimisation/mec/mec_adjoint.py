# -*- coding: utf-8 -*-
"""
Adjoint (vector-Jacobian product) of the batched meshed MEC (mec/gpu_solver.py) w.r.t. the per-cell material arrays.

For converged items r(a, theta) = 0 and an output J = sum_b ct_b . psi_b (psi = phase flux linkages, linear in a):
  1. g = dJ/da = linkage^T ct                         (fold of the cell-mean transpose)
  2. Jac^T lam = g                                    (the Newton block bands, transposed; batched block-Thomas)
  3. dJ/dtheta = -lam^T dr/dtheta                     (local per cell, see below)
theta = iron fraction f and remanence Br (x, y) per cell of the MEC grid; the interface normals and mu_n are held fixed.

lam^T r = sum_b dh_b (Rh_b ph_b - Fh_b) + dv_b (Rv_b pv_b - Fv_b) - lam^T I,  (dh, dv) = D full(lam).
Rh = W_h(nu_x), Rv = W_v(nu_y) are sums of half-cell reluctances, so
  d(lam^T r)/df_c = W_h^T(dh ph)_c dnu_x/df_c + W_v^T(dv pv)_c dnu_y/df_c,
where dnu/df is taken at fixed cell B. nu_x, nu_y of a cell depend only on that cell's f (and B), so dnu/df of all cells
is one central difference of nu_xy with every cell perturbed at once (exact up to O(eps^2), no per-cell loop).
Empty cells (f <= F_MIN) get zero sensitivity, as in mec/homog.py (a thin iron sliver saturates at once; growing iron from
void needs a SIMP-type interpolation, not done here).
Br enters only the MMF sources: dJ/dbrx = nupm lx (dh + shift(dh)), dJ/dbry = nupm ly (dv + shift(dv)).

Backend: the XP wrapper of gpu_solver (numpy or torch), so the same code runs on the GPU.
    python -m mec.mec_adjoint check mec/gpu/V0_coarse_map.npz      (finite-difference check, numpy, a few items)
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from mec.gpu_solver import (XP, Solver, full, fold, D_op, nu_xy, linkage, _load, _items, F_MIN)


def linkage_T(G, ct, Wt):
    """transpose of linkage: ct [B, 3] -> dJ/da [B, nr, nx]"""
    xp = G.xp
    dAc = (ct[:, :, None, None] * Wt).sum(1)                         # [B, ny, nx]
    V = xp.zeros((dAc.shape[0], G.ny + 1, G.nx + 1))
    q = 0.25 * dAc
    V[:, :-1, :G.nx] = V[:, :-1, :G.nx] + q
    V[:, :-1, 1:] = V[:, :-1, 1:] + q
    V[:, 1:, :G.nx] = V[:, 1:, :G.nx] + q
    V[:, 1:, 1:] = V[:, 1:, 1:] + q
    return fold(G, V)


def transpose_bands(xp, L, Dg, U):
    """block bands of Jac^T from those of Jac. Band entry [b, i, k, j] couples (i, j) to (i + di, j + k - 1); then
    Jac^T: L'[i, k, j] = U[i-1, 2-k, j+k-1], D'[i, k, j] = D[i, 2-k, j+k-1], U'[i, k, j] = L[i+1, 2-k, j+k-1]"""
    def flip(X):
        return xp.cat([xp.roll(X[:, :, 2 - k:3 - k, :], -(k - 1), 3) for k in range(3)], 2)
    Lt, Dt, Ut = xp.zeros(L.shape), flip(Dg), xp.zeros(U.shape)
    Lt[:, 1:] = flip(U)[:, :-1]
    Ut[:, :-1] = flip(L)[:, 1:]
    return Lt, Dt, Ut


def WhT(G, w):
    """transpose of W_h (per-cell weight of horizontal-branch quantities), without the hx factor"""
    return w + G.xp.roll(w, 1, 2)


def WvT(G, w):
    """transpose of W_v, without the hy factor: w [B, ny-1, nx] -> [B, ny, nx]"""
    xp = G.xp
    out = xp.zeros((w.shape[0], G.ny, G.nx))
    out[:, :-1] = out[:, :-1] + w
    out[:, 1:] = out[:, 1:] + w
    return out


def dnu_df(S, bx, by, eps=1e-7):
    """d nu_x / d f, d nu_y / d f at fixed cell B (central difference, all cells at once; one-sided next to F_MIN)"""
    xp, G, M = S.xp, S.G, S.M
    f0 = M.f
    h = eps * xp.maximum(xp.asarray(1.0) + 0 * f0, f0)
    lo_ok = (f0 - h) > F_MIN
    out = []
    try:
        M.f = f0 + h
        xp_, yp_, _ = nu_xy(G, M, S.sr, S.ss, bx, by)
        M.f = xp.where(lo_ok, f0 - h, f0)
        xm_, ym_, _ = nu_xy(G, M, S.sr, S.ss, bx, by)
    finally:
        M.f = f0
    den = xp.where(lo_ok, 2 * h, h)
    for p_, m_ in ((xp_, xm_), (yp_, ym_)):
        d = (p_ - m_) / den
        out.append(xp.where(f0 > F_MIN, d, 0 * d))
    return out


def vjp(S, a, ct, Wt):
    """dJ/d(f, brx, bry) [B, ny, nx] each for J = sum ct . linkage(a); S: Solver of the items, a: converged unknowns"""
    xp, G = S.xp, S.G
    B = a.shape[0]
    g = linkage_T(G, ct, Wt)
    r, st = S.residual(a)
    L, Dg, U = S.blocks(st, B)
    Lt, Dt, Ut = transpose_bands(xp, L, Dg, U)
    lam = S.block_solve(Lt, Dt, Ut, g)
    Af = full(G, a)
    Lf = full(G, lam)
    from mec.gpu_solver import B_op
    bx, by = B_op(G, Af)
    ph, pv = D_op(G, Af)
    dh, dv = D_op(G, Lf)
    dnx, dny = dnu_df(S, bx, by)
    dlr_df = G.hx * WhT(G, dh * ph) * dnx + G.hy * WvT(G, dv * pv) * dny
    sh = xp.roll(dh, 1, 2)
    sh[:, :, 0] = G.s * sh[:, :, 0]
    g_brx = G.nupm * G.lx * (dh + sh)
    g_bry = G.nupm * G.ly * WvT(G, dv)
    return -dlr_df, g_brx, g_bry, lam


# ============================================================================ checks
def check(path, n_items=2, cells=6, eps=1e-6, seed=0):
    xp = XP("numpy")
    D = np.load(path, allow_pickle=True)
    G, sr, ss = _load(D, xp)
    rng = np.random.default_rng(seed)
    # items with load (largest |I|) so that saturation and the Jacobian matter
    I = np.hypot(D["item_Id"], D["item_Iq"])
    sel = np.argsort(-I)[: 1][[0] * 0] if False else np.r_[np.argmax(I), np.argmin(I)][:n_items]
    M, nb = _items(D, xp, sel)
    S = Solver(xp, G, M, sr, ss)
    t0 = time.time()
    a, res, its = S.solve(tol=1e-12, maxit=80)
    Wt = np.broadcast_to(D["Wt"], (nb,) + D["Wt"].shape).copy()
    ct = rng.standard_normal((nb, 3))
    J0 = float((ct * linkage(G, a, Wt)).sum())
    t1 = time.time()
    gf, gx, gy, lam = vjp(S, a, ct, Wt)
    t2 = time.time()
    print(f"forward {t1 - t0:.1f} s (res {res.max():.1e}, its {its.tolist()}), adjoint {t2 - t1:.1f} s")
    # transpose check: <Jac^T lam, v> = <lam, Jac v>
    r, st = S.residual(a)
    v = rng.standard_normal(a.shape)
    Jv = S.jvp(st, v)
    L, Dg, U = S.blocks(st, nb)
    Lt, Dt, Ut = transpose_bands(xp, L, Dg, U)
    g = linkage_T(G, ct, Wt)
    # Jac^T lam should equal g: test via <g, v> = <lam, Jac v>
    print(f"transpose check <g, v> {float((g * v).sum()):.6e} vs <lam, Jv> {float((lam * Jv).sum()):.6e}")

    def J_of(fmod=None, bxmod=None, bymod=None):
        M2, _ = _items(D, xp, sel)
        if fmod is not None:
            M2.f = fmod
        if bxmod is not None:
            M2.brx = bxmod
        if bymod is not None:
            M2.bry = bymod
        S2 = Solver(xp, G, M2, sr, ss)
        a2, r2, _ = S2.solve(a0=a.copy(), tol=1e-13, maxit=80)
        return float((ct * linkage(G, a2, Wt)).sum())

    out = []
    # cells: partial iron cells (bridges), full iron cells and magnet cells, item 0
    f = M.f
    part = np.argwhere((f[0] > 0.05) & (f[0] < 0.95))
    iron = np.argwhere((f[0] > 0.999) & (M.st[0] < 0.5))
    mag = np.argwhere(np.hypot(M.brx[0], M.bry[0]) > 0.1)
    picks = [("partial f", tuple(part[k])) for k in rng.choice(len(part), min(cells, len(part)), replace=False)]
    picks += [("iron f", tuple(iron[k])) for k in rng.choice(len(iron), 2, replace=False)]
    for name, (i, j) in picks:
        fp, fm = f.copy(), f.copy()
        h = eps * max(1.0, f[0, i, j])
        fp[0, i, j] += h
        fm[0, i, j] -= h
        fd = (J_of(fmod=fp) - J_of(fmod=fm)) / (2 * h)
        out.append((name, i, j, float(gf[0, i, j]), fd))
    for k in rng.choice(len(mag), 2, replace=False):
        i, j = mag[k]
        for comp, arr, gg in (("brx", M.brx, gx), ("bry", M.bry, gy)):
            p_, m_ = arr.copy(), arr.copy()
            p_[0, i, j] += 1e-3
            m_[0, i, j] -= 1e-3
            fd = (J_of(**{("bxmod" if comp == "brx" else "bymod"): p_}) -
                  J_of(**{("bxmod" if comp == "brx" else "bymod"): m_})) / 2e-3
            out.append((comp, int(i), int(j), float(gg[0, i, j]), fd))
    print(f"J0 = {J0:.6e}")
    print(f"{'param':10s} {'cell':>10s} {'adjoint':>14s} {'FD':>14s} {'rel err':>10s}")
    for name, i, j, ad, fd in out:
        rel = abs(ad - fd) / max(abs(fd), 1e-12 * abs(J0) + 1e-30)
        print(f"{name:10s} {f'({i},{j})':>10s} {ad:14.6e} {fd:14.6e} {rel:10.2e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("batch")
    c.add_argument("--items", type=int, default=2)
    c.add_argument("--cells", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.batch, a.items, a.cells)


if __name__ == "__main__":
    main()
