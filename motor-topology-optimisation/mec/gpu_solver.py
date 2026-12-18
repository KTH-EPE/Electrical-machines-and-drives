# -*- coding: utf-8 -*-
"""
Batched meshed MEC (MBGRN with partial cells, mec/homog.py) on a structured polar grid for GPUs.

Same discretisation as HomMBGRN (identical numbers), written as stencil operations on arrays [batch, row, column]
so that one call solves many (design, rotor position, current) items at once:
  vertex unknowns A on rows 1..ny-1 (rows 0, ny Dirichlet), anti-periodic in theta;
  residual  r = D^T (R phi - F) - la I_loop,  phi = la D a,  R = W nu(B)  (nu_x, nu_y of the laminated partial cells);
  Newton: the Jacobian couples vertex rows i-1..i+1 and columns j-1..j+1 -> its three block diagonals are extracted with
  9 Jacobian-vector products (3 x 3 colouring) and solved by a batched block-tridiagonal LU (dense nx x nx blocks:
  matrix products on the GPU); per-item backtracking line search.
Backends: numpy (CPU, used for the check against HomMBGRN) or torch (CUDA). Only numpy / torch are imported, so the
GPU job does not need scipy, matplotlib or the rest of the repo; inputs come from mec/gpu_batch.py prepare (npz).

python -m mec.gpu_solver batch.npz out.npz [--device cuda] [--chunk 256]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0
F_MIN = 1e-3


class XP:
    """minimal array backend: numpy or torch"""

    def __init__(self, name="numpy", device="cpu"):
        self.name = name
        if name == "torch":
            import torch
            self.t = torch
            self.dev = torch.device(device)
            self.dt64 = torch.float64
        else:
            self.t = None

    def asarray(self, a):
        if self.t is None:
            return np.asarray(a, dtype=float)
        return self.t.as_tensor(np.asarray(a, dtype=float), dtype=self.dt64, device=self.dev)

    def zeros(self, shape):
        return np.zeros(shape) if self.t is None else self.t.zeros(shape, dtype=self.dt64, device=self.dev)

    def roll(self, a, s, axis):
        return np.roll(a, s, axis=axis) if self.t is None else self.t.roll(a, s, dims=axis)

    def where(self, c, a, b):
        return np.where(c, a, b) if self.t is None else self.t.where(c, a, b)

    def sqrt(self, a):
        return np.sqrt(a) if self.t is None else self.t.sqrt(a)

    def solve(self, A, B):
        return np.linalg.solve(A, B) if self.t is None else self.t.linalg.solve(A, B)

    def inv(self, A):
        # torch.linalg.inv checks the result on the host after every call (a device sync per block row); inv_ex does not
        return np.linalg.inv(A) if self.t is None else self.t.linalg.inv_ex(A)[0]

    def f32(self, a):
        return a.astype(np.float32) if self.t is None else a.float()

    def f64(self, a):
        return a.astype(np.float64) if self.t is None else a.double()

    def zeros32(self, shape):
        return np.zeros(shape, np.float32) if self.t is None else self.t.zeros(shape, dtype=self.t.float32, device=self.dev)

    def sync(self):
        if self.t is not None and self.dev.type == "cuda":
            self.t.cuda.synchronize()

    def cat(self, xs, axis):
        return np.concatenate(xs, axis=axis) if self.t is None else self.t.cat(xs, dim=axis)

    def norm(self, a):
        """per-item 2-norm over all but the first axis"""
        if self.t is None:
            return np.sqrt((a.reshape(a.shape[0], -1) ** 2).sum(1))
        return self.t.sqrt((a.reshape(a.shape[0], -1) ** 2).sum(1))

    def searchsorted(self, x, v):
        return np.searchsorted(x, v) if self.t is None else self.t.searchsorted(x, v.contiguous())

    def ix(self, i):
        """integer index array usable on this backend"""
        return np.asarray(i) if self.t is None else self.t.as_tensor(np.asarray(i), device=self.dev)

    def numpy(self, a):
        return a if self.t is None else a.detach().cpu().numpy()

    def clip(self, a, lo, hi):
        return np.clip(a, lo, hi) if self.t is None else self.t.clamp(a, lo, hi)

    def maximum(self, a, b):
        return np.maximum(a, b) if self.t is None else self.t.maximum(a, b)


class Steel:
    """nu(b^2), dnu/db^2 of opt.materials.BHCurve: PCHIP pieces in b^2 + air-line continuation (same numbers)"""

    def __init__(self, xp, x, c, b2max, Bm, Hm):
        self.xp = xp
        self.x = xp.asarray(x)
        self.c = xp.asarray(c)               # [4, n-1] PPoly coefficients (power 3..0)
        self.b2max, self.Bm, self.Hm = float(b2max), float(Bm), float(Hm)

    def __call__(self, b2):
        xp = self.xp
        b2c = xp.clip(b2, 1e-8, self.b2max)
        k = xp.clip(xp.searchsorted(self.x, b2c) - 1, 0, self.x.shape[0] - 2)
        t = b2c - self.x[k]
        c0, c1, c2, c3 = self.c[0][k], self.c[1][k], self.c[2][k], self.c[3][k]
        nu = ((c0 * t + c1) * t + c2) * t + c3
        dnu = (3 * c0 * t + 2 * c1) * t + c2
        # extrapolation of the PCHIP inside (b2 < 1e-8 clipped as numpy does); beyond the table: air line
        far = b2 > self.b2max
        Bf = xp.sqrt(xp.clip(b2, self.b2max, None))
        nu_far = (self.Hm + (Bf - self.Bm) * NU0) / Bf
        dnu_far = (self.Bm * NU0 - self.Hm) / Bf ** 2 / (2 * Bf)
        return xp.where(far, nu_far, nu), xp.where(far, dnu_far, dnu)


class Grid:
    """geometry shared by all items of a batch (metric of PolarProblem, flattened per cell as [ny, nx])"""

    def __init__(self, xp, g):
        self.xp = xp
        for k in ("hx", "hy", "lx", "ly", "area", "wx", "wlo", "whi"):
            setattr(self, k, xp.asarray(g[k]))
        self.la = float(g["la"])
        self.s = float(g["s_wrap"])
        self.nupm = float(g["nupm"])
        self.ny, self.nx = self.hx.shape
        self.nr = self.ny - 1


class Batch:
    """per-item material arrays [B, ny, nx]: f, nxn, nyn (interface normal), mu_n, brx, bry, jz, st (stator mask)"""

    def __init__(self, xp, d):
        for k in ("f", "nxn", "nyn", "mu_n", "brx", "bry", "jz", "st"):
            setattr(self, k, xp.asarray(d[k]))


# ============================================================================ operators
def full(G, a):
    """unknowns [B, nr, nx] -> vertex array [B, ny+1, nx+1] (Dirichlet rows, wrap column with sign)"""
    xp = G.xp
    B = a.shape[0]
    Af = xp.zeros((B, G.ny + 1, G.nx + 1))
    Af[:, 1:G.ny, :G.nx] = a
    Af[:, :, G.nx] = G.s * Af[:, :, 0]
    return Af


def fold(G, V):
    """vertex array [B, ny+1, nx+1] -> unknown rows / columns (wrap column folded with sign)"""
    V[:, :, 0] = V[:, :, 0] + G.s * V[:, :, G.nx]
    return V[:, 1:G.ny, :G.nx]


def D_op(G, Af):
    la = G.la
    ph = la * (Af[:, 1:, 1:] - Af[:, :-1, 1:])                    # [B, ny, nx]
    pv = la * (-Af[:, 1:G.ny, 1:] + Af[:, 1:G.ny, :G.nx])         # [B, ny-1, nx]
    return ph, pv


def DT_op(G, qh, qv):
    la = G.la
    V = G.xp.zeros((qh.shape[0], G.ny + 1, G.nx + 1))
    V[:, 1:, 1:] = V[:, 1:, 1:] + la * qh
    V[:, :-1, 1:] = V[:, :-1, 1:] - la * qh
    V[:, 1:G.ny, 1:] = V[:, 1:G.ny, 1:] - la * qv
    V[:, 1:G.ny, :G.nx] = V[:, 1:G.ny, :G.nx] + la * qv
    return fold(G, V)


def B_op(G, Af):
    a00, a01 = Af[:, :-1, :G.nx], Af[:, :-1, 1:]
    a10, a11 = Af[:, 1:, :G.nx], Af[:, 1:, 1:]
    bx = 0.5 / G.wx * (a10 + a11 - a00 - a01)
    by = -0.5 / G.wlo * a01 - 0.5 / G.whi * a11 + 0.5 / G.wlo * a00 + 0.5 / G.whi * a10
    return bx, by


def W_h(G, cx):
    """cell quantity (x half-branch weighted) -> horizontal branch sum of the cell and its right neighbour"""
    t = G.hx * cx
    return t + G.xp.roll(t, -1, 2)


def W_v(G, cy):
    t = G.hy * cy
    return t[:, :-1] + t[:, 1:]


def sources(G, M):
    """PM MMF per branch and la x enclosed loop current per vertex"""
    xp = G.xp
    tx = M.brx * G.lx
    sh = xp.roll(tx, -1, 2)
    sh[:, :, G.nx - 1] = G.s * sh[:, :, G.nx - 1]
    Fh = G.nupm * (tx + sh)
    ty = M.bry * G.ly
    Fv = G.nupm * (ty[:, :-1] + ty[:, 1:])
    q = G.area * M.jz / 4
    V = xp.zeros((q.shape[0], G.ny + 1, G.nx + 1))
    V[:, :-1, :-1] = V[:, :-1, :-1] + q
    V[:, 1:, :-1] = V[:, 1:, :-1] + q
    V[:, :-1, 1:] = V[:, :-1, 1:] + q
    V[:, 1:, 1:] = V[:, 1:, 1:] + q
    return Fh, Fv, G.la * fold(G, V)


def nu_xy(G, M, steel_r, steel_s, bx, by):
    """HomProblem(2).nu_xy, vectorised: branch reluctivities and d nu_{x,y} / d B_{x,y}"""
    xp = G.xp
    f = M.f
    a, b = M.nxn, M.nyn
    nun = NU0 / M.mu_n
    ir = f > F_MIN
    fi = xp.where(ir, f, 1.0 + 0 * f)
    mx, my = -b, a
    Bn = bx * a + by * b
    Bm = bx * mx + by * my
    b2 = (Bm / fi) ** 2 + Bn ** 2
    nr_, dr_ = steel_r(b2)
    ns_, ds_ = steel_s(b2)
    st = M.st > 0.5
    nfe = xp.where(st, ns_, nr_)
    dnfe = xp.where(st, ds_, dr_)
    par = 1.0 / (fi / nfe + (1 - fi) / nun)
    perp = fi * nfe + (1 - fi) * nun
    cx, cy = a ** 2, b ** 2
    nux = xp.where(ir, cx * perp + (1 - cx) * par, nun)
    nuy = xp.where(ir, cy * perp + (1 - cy) * par, nun)
    dpar = par ** 2 * fi / nfe ** 2
    gx = cx * fi + (1 - cx) * dpar
    gy = cy * fi + (1 - cy) * dpar
    db2x = 2 * Bm * mx / fi ** 2 + 2 * Bn * a
    db2y = 2 * Bm * my / fi ** 2 + 2 * Bn * b
    z = 0 * f
    dxx = xp.where(ir, gx * dnfe * db2x, z)
    dxy = xp.where(ir, gx * dnfe * db2y, z)
    dyx = xp.where(ir, gy * dnfe * db2x, z)
    dyy = xp.where(ir, gy * dnfe * db2y, z)
    return nux, nuy, (dxx, dxy, dyx, dyy)


PROF = {}                                                          # accumulated wall time per solver phase [s]


class _Tick:
    def __init__(self, xp, key):
        self.xp, self.key = xp, key

    def __enter__(self):
        self.xp.sync()
        self.t = time.time()

    def __exit__(self, *a):
        self.xp.sync()
        PROF[self.key] = PROF.get(self.key, 0.0) + time.time() - self.t


class Solver:
    def __init__(self, xp, G, M, steel_r, steel_s):
        self.xp, self.G, self.M, self.sr, self.ss = xp, G, M, steel_r, steel_s
        self.Fh, self.Fv, self.Iloop = sources(G, M)
        z = xp.zeros(M.f.shape)
        fT = DT_op(G, self.Fh + 0 * z, self.Fv + 0 * z[:, :-1])
        self.r0 = xp.maximum(xp.norm(self.Iloop) + xp.norm(fT), 1e-30 + 0 * xp.norm(self.Iloop))

    def residual(self, a):
        G = self.G
        Af = full(G, a)
        bx, by = B_op(G, Af)
        nux, nuy, d = nu_xy(G, self.M, self.sr, self.ss, bx, by)
        Rh, Rv = W_h(G, nux), W_v(G, nuy)
        ph, pv = D_op(G, Af)
        r = DT_op(G, Rh * ph - self.Fh, Rv * pv - self.Fv) - self.Iloop
        return r, (Rh, Rv, ph, pv, d)

    def jvp(self, st, v):
        G = self.G
        Rh, Rv, ph, pv, (dxx, dxy, dyx, dyy) = st
        Vf = full(G, v)
        dh, dv = D_op(G, Vf)
        gx, gy = B_op(G, Vf)
        th = W_h(G, dxx * gx + dxy * gy)
        tv = W_v(G, dyx * gx + dyy * gy)
        return DT_op(G, Rh * dh + ph * th, Rv * dv + pv * tv)

    def blocks(self, st, B):
        """the three block diagonals of the Jacobian as column bands [B, nr, 3, nx]: entry [b, i, k, j] couples unknown
        (row i, column j) to (row i + di, column j + k - 1 mod nx), di = -1 (L), 0 (D), +1 (U); extracted by 3 x 3
        colouring (rows i-1..i+1 and columns j-1..j+1 are distinct mod 3; nx multiple of 3)"""
        xp, G = self.xp, self.G
        nr, nx = G.nr, G.nx
        assert nx % 3 == 0, "nx must be a multiple of 3 for the colouring"
        L = xp.zeros((B, nr, 3, nx))
        Dg = xp.zeros((B, nr, 3, nx))
        U = xp.zeros((B, nr, 3, nx))
        cols = np.arange(nx)
        ir = np.arange(nr)
        for cr in range(3):
            for cc in range(3):
                v = xp.zeros((B, nr, nx))
                v[:, cr::3, cc::3] = 1.0
                Jv = self.jvp(st, v)                                     # [B, nr, nx]
                for di, blk in ((-1, L), (0, Dg), (1, U)):
                    rows = ir[(ir + di >= 0) & (ir + di < nr) & ((ir + di) % 3 == cr)]
                    if len(rows) == 0:
                        continue
                    for dj in (-1, 0, 1):
                        jo = cols[((cols + dj) % nx) % 3 == cc]
                        R_, O_ = np.meshgrid(rows, jo, indexing="ij")
                        if xp.t is not None:
                            R_, O_ = (xp.t.as_tensor(np.ascontiguousarray(z), device=xp.dev) for z in (R_, O_))
                        blk[:, R_, dj + 1, O_] = Jv[:, R_, O_]
        return L, Dg, U

    def _band_left(self, Bd, X):
        """(banded matrix) @ X: Bd [B, 3, nx], X [B, nx, m] -> [B, nx, m]"""
        xp = self.xp
        return sum(Bd[:, k, :, None] * xp.roll(X, -(k - 1), 1) for k in range(3))

    def _band_right(self, X, Bd):
        """X @ (banded matrix): X [B, m, nx], Bd [B, 3, nx] -> [B, m, nx]"""
        xp = self.xp
        return sum(xp.roll(X * Bd[:, k, None, :], k - 1, 2) for k in range(3))

    def _band_dense(self, Bd):
        """column band [..., 3, nx] -> dense [..., nx, nx] (periodic in the column); all rows at once if 4-D"""
        xp, nx = self.xp, self.G.nx
        Dn = xp.zeros(tuple(Bd.shape[:-2]) + (nx, nx))
        j = np.arange(nx)
        for k in range(3):
            jj, cc = xp.ix(j), xp.ix((j + k - 1) % nx)
            Dn[..., jj, cc] = Dn[..., jj, cc] + Bd[..., k, :]
        return Dn

    def factor(self, L, Dg, U):
        """block-Thomas factorisation with banded L, D, U: Sinv_i = (D_i - L_i G_{i-1})^-1 and G_i = Sinv_i U_i (dense,
        [B, nr, nx, nx]); only the inversion is O(nx^3), the band products are O(nx^2)"""
        xp, nr, nx = self.xp, self.G.nr, self.G.nx
        B = Dg.shape[0]
        lowp = getattr(self, "lowp", False)                            # inverses and G in float32 (inexact Newton)
        z = xp.zeros32 if lowp else xp.zeros
        Sinv = z((B, nr, nx, nx))
        Gs = z((B, nr, nx, nx))
        dense = xp.t is not None                                       # GPU: dense GEMMs beat band rolls / scatters
        for i in range(nr):
            S = self._band_dense(Dg[:, i])
            if i > 0:
                Gp = xp.f64(Gs[:, i - 1]) if lowp else Gs[:, i - 1]
                S = S - (self._band_dense(L[:, i]) @ Gp if dense else self._band_left(L[:, i], Gp))
            Si = xp.inv(xp.f32(S)) if lowp else xp.inv(S)
            Sinv[:, i] = Si
            if dense:
                Gs[:, i] = Si @ (xp.f32(self._band_dense(U[:, i])) if lowp else self._band_dense(U[:, i]))
            else:
                Gi = self._band_right(xp.f64(Si) if lowp else Si, U[:, i])
                Gs[:, i] = xp.f32(Gi) if lowp else Gi
        return dict(L=L, Sinv=Sinv, G=Gs)

    def apply(self, F, rhs):
        """solve with a stored factorisation: rhs [B, nr, nx] -> x"""
        xp, nr = self.xp, self.G.nr
        L, Sinv, Gs = F["L"], F["Sinv"], F["G"]
        g = xp.zeros(rhs.shape)
        gm = None
        lowp = Sinv.dtype != rhs.dtype
        mm = (lambda A, v: xp.f64(A @ xp.f32(v))) if lowp else (lambda A, v: A @ v)
        for i in range(nr):
            r = rhs[:, i, :, None] if i == 0 else rhs[:, i, :, None] - self._band_left(L[:, i], gm)
            gm = mm(Sinv[:, i], r)
            g[:, i] = gm[:, :, 0]
        x = xp.zeros(rhs.shape)
        xn = g[:, nr - 1, :, None]
        x[:, nr - 1] = xn[:, :, 0]
        for i in range(nr - 2, -1, -1):
            xn = g[:, i, :, None] - mm(Gs[:, i], xn)
            x[:, i] = xn[:, :, 0]
        return x

    def block_solve(self, L, Dg, U, rhs):
        """batched block-tridiagonal solve without storing the factorisation (block Thomas with one solve per block row
        for [U_i, r_i] together; the fastest variant on the GPU: getrf + getrs, no explicit inverse)"""
        xp, nr = self.xp, self.G.nr
        lowp = getattr(self, "lowp", False)
        Gs, gs = [], []
        Gm, gm = None, None
        Ld_all, Dd_all, Ud_all = self._band_dense(L), self._band_dense(Dg), self._band_dense(U)   # 3 scatters in total
        for i in range(nr):
            S = Dd_all[:, i]
            r = rhs[:, i, :, None]
            if i > 0:
                Ld = Ld_all[:, i]
                S = S - Ld @ Gm
                r = r - Ld @ gm
            Ub = Ud_all[:, i]
            if lowp:
                X = xp.f64(xp.solve(xp.f32(S), xp.f32(xp.cat([Ub, r], 2))))
            else:
                X = xp.solve(S, xp.cat([Ub, r], 2))
            Gm, gm = X[:, :, :-1], X[:, :, -1:]
            Gs.append(Gm)
            gs.append(gm)
        x = xp.zeros(rhs.shape)
        xn = gs[-1]
        x[:, nr - 1] = xn[:, :, 0]
        for i in range(nr - 2, -1, -1):
            xn = gs[i] - Gs[i] @ xn
            x[:, i] = xn[:, :, 0]
        return x

    def sub(self, ix):
        """the same solver restricted to the items ix (shares grid and steel; sliced sources and materials)"""
        xp = self.xp
        t = xp.ix(ix)
        S = object.__new__(Solver)
        S.xp, S.G, S.sr, S.ss = xp, self.G, self.sr, self.ss
        S.lowp = getattr(self, "lowp", False)
        M = object.__new__(Batch)
        for k in ("f", "nxn", "nyn", "mu_n", "brx", "bry", "jz", "st"):
            setattr(M, k, getattr(self.M, k)[t])
        S.M = M
        S.Fh, S.Fv, S.Iloop, S.r0 = self.Fh[t], self.Fv[t], self.Iloop[t], self.r0[t]
        return S

    def solve(self, a0=None, tol=1e-8, maxit=60, verbose=False, reuse=1, slow=0.9, strict_ls=False):
        """Newton with backtracking per item, only on the items not yet converged. The block-Thomas factorisation of the
        Jacobian is kept per item and reused for up to `reuse` steps (chord / Shamanskii); an item gets a fresh
        factorisation when its last step needed a line search or reduced its residual by less than `slow`.
        reuse=1 gives the plain Newton method.
        strict_ls: when no step length in the line search reduces the residual, take the step length with the lowest
        residual instead of the last (tiny) one even if it increased the residual (default False = previous behaviour)."""
        xp, G = self.xp, self.G
        B = self.M.f.shape[0]
        a = xp.zeros((B, G.nr, G.nx)) if a0 is None else a0
        with _Tick(xp, "residual"):
            r, _ = self.residual(a)
        res = xp.numpy(xp.norm(r) / self.r0)
        its = np.zeros(B, int)
        age = np.full(B, 10 ** 6)                                   # steps since the item's factorisation
        stale = np.ones(B, bool)
        F, f_items = None, np.zeros(0, int)
        t0 = time.time()
        for it in range(1, maxit + 1):
            act = np.nonzero(res >= tol)[0]
            if len(act) == 0:
                break
            S = self if len(act) == B else self.sub(act)
            ti = xp.ix(act)
            aa = a if len(act) == B else a[ti]
            rsa = res[act]
            if F is not None and len(act) < len(f_items):          # keep the stored factors of the active items only
                pos = xp.ix(np.searchsorted(f_items, act))
                F = {k: v[pos] for k, v in F.items()}
            f_items = act.copy()
            need = stale[act] | (age[act] >= reuse) | (F is None and reuse > 1)
            with _Tick(xp, "residual"):
                ra, st = S.residual(aa)
            if reuse <= 1:                                         # plain Newton: direct block solve, nothing stored
                with _Tick(xp, "jacobian blocks"):
                    L, Dg, U = S.blocks(st, len(act))
                with _Tick(xp, "factor"):
                    da = S.block_solve(L, Dg, U, -ra)
                del L, Dg, U
                PROF["factorisations"] = PROF.get("factorisations", 0) + len(act)
                need = np.zeros(len(act), bool)
            elif need.any():
                nidx = np.nonzero(need)[0]
                Sn = S if need.all() else S.sub(nidx)
                stn = st if need.all() else _take(st, xp.ix(nidx))
                with _Tick(xp, "jacobian blocks"):
                    L, Dg, U = Sn.blocks(stn, len(nidx))
                with _Tick(xp, "factor"):
                    Fn = Sn.factor(L, Dg, U)
                del L, Dg, U
                if F is None or need.all():
                    F = Fn
                else:
                    pn = xp.ix(nidx)
                    for k in F:
                        F[k][pn] = Fn[k]
                age[act[nidx]] = 0
                PROF["factorisations"] = PROF.get("factorisations", 0) + len(nidx)
            if reuse > 1:
                with _Tick(xp, "apply"):
                    da = S.apply(F, -ra)
            age[act] += 1
            lam = np.ones(len(act))
            ok = np.zeros(len(act), bool)
            best_r, best_l = np.full(len(act), np.inf), np.ones(len(act))
            with _Tick(xp, "line search"):
                for _ in range(12):
                    an = aa + xp.asarray(lam)[:, None, None] * da
                    rn, _ = S.residual(an)
                    rs = xp.numpy(xp.norm(rn) / S.r0)
                    better = rs < best_r
                    best_r, best_l = np.where(better, rs, best_r), np.where(better, lam, best_l)
                    ok |= (rs < (1 - 1e-4 * lam) * rsa) | (lam < 1e-3)
                    if ok.all():
                        break
                    lam = np.where(ok, lam, lam * 0.5)
                if strict_ls:
                    bad = rs >= rsa
                    if bad.any():                                  # no decrease: best tried step (or none)
                        lam = np.where(bad, np.where(best_r < rsa, best_l, 0.0), lam)
                        an = aa + xp.asarray(lam)[:, None, None] * da
                        rn, _ = S.residual(an)
                        rs = xp.numpy(xp.norm(rn) / S.r0)
            stale[act] = (lam < 1) | (rs > slow * rsa)
            if len(act) == B:
                a = an
            else:
                a[ti] = an
            res[act] = rs
            its[act] += 1
            if verbose:
                print(f"   newton {it}: active {len(act)}, refactored {int(need.sum())}, max |r| {res.max():.2e}, "
                      f"{time.time() - t0:.1f} s", flush=True)
        return a, res, its


def _take(st, t):
    """slice the Newton state (Rh, Rv, phi_h, phi_v, (dxx, dxy, dyx, dyy)) to the items t"""
    Rh, Rv, ph, pv, d = st
    return Rh[t], Rv[t], ph[t], pv[t], tuple(x[t] for x in d)


def linkage(G, a, Wt):
    """phase flux linkages [B, 3]: -(2p / npcp la) Wt . cell-mean A (Wt [B, 3, ny, nx] incl. the factor)"""
    xp = G.xp
    Af = full(G, a)
    Ac = 0.25 * (Af[:, :-1, :G.nx] + Af[:, :-1, 1:] + Af[:, 1:, :G.nx] + Af[:, 1:, 1:])
    return (Wt * Ac[:, None]).reshape(Ac.shape[0], 3, -1).sum(-1)


def _load(D, xp):
    G = Grid(xp, {k[2:]: D[k] for k in D.files if k.startswith("g_")})
    sr = Steel(xp, D["sr_x"], D["sr_c"], *D["sr_lim"])
    ss = Steel(xp, D["ss_x"], D["ss_c"], *D["ss_lim"])
    return G, sr, ss


def _items(D, xp, sel):
    ish = D["item_shift"][sel]
    jz = -np.einsum("blz,lzij->bij", D["item_Jl"][sel], D["wl"])
    return Batch(xp, dict(f=D["sh_f"][ish], nxn=D["sh_nx"][ish], nyn=D["sh_ny"][ish], mu_n=D["sh_mun"][ish],
                          brx=D["sh_brx"][ish], bry=D["sh_bry"][ish], jz=jz,
                          st=np.broadcast_to(D["st"], jz.shape).copy())), len(ish)


def solve_items(D, xp, sel, verbose=True, a0=None, return_a=False, reuse=1, lowp=False):
    G, sr, ss = _load(D, xp)
    M, nb = _items(D, xp, sel)
    S = Solver(xp, G, M, sr, ss)
    S.lowp = lowp
    a, res, its = S.solve(a0=None if a0 is None else xp.asarray(a0), verbose=verbose, reuse=reuse)
    Wt = xp.asarray(np.broadcast_to(D["Wt"], (nb,) + D["Wt"].shape).copy())
    psi = xp.numpy(linkage(G, a, Wt))
    return (psi, res, its, xp.numpy(a)) if return_a else (psi, res, its)


def warm_order(D, stride=3):
    """seed items (a coarse sub-grid of the (Id, Iq) points, all positions) and, for every other item, the seeds with the
    same position whose bilinear interpolation in (Id, Iq) starts its Newton iteration (nearest seed if a corner is missing).
    Returns seeds, rest, src: list per item of (seed item, weight) pairs (empty for seeds)."""
    Id, Iq, sh = D["item_Id"], D["item_Iq"], D["item_shift"]
    ui, uq = np.unique(Id), np.unique(Iq)
    pick = lambda u: np.unique(np.r_[u[::stride], u[-1]])
    si, sq = pick(ui), pick(uq)
    seed = np.isin(Id, si) & np.isin(Iq, sq)
    seeds = np.nonzero(seed)[0]
    look = {(float(Id[k]), float(Iq[k]), int(sh[k])): k for k in seeds}
    scale = max(np.abs(Id).max(), np.abs(Iq).max(), 1.0)
    src = [[] for _ in range(len(Id))]
    for n in np.nonzero(~seed)[0]:
        x, y, s_ = float(Id[n]), float(Iq[n]), int(sh[n])
        kx = int(np.clip(np.searchsorted(si, x) - 1, 0, len(si) - 2)) if len(si) > 1 else 0
        ky = int(np.clip(np.searchsorted(sq, y) - 1, 0, len(sq) - 2)) if len(sq) > 1 else 0
        xs = si[kx:kx + 2] if len(si) > 1 else si[:1]
        ys = sq[ky:ky + 2] if len(sq) > 1 else sq[:1]
        wx = [1.0] if len(xs) == 1 else [(xs[1] - x) / (xs[1] - xs[0]), (x - xs[0]) / (xs[1] - xs[0])]
        wy = [1.0] if len(ys) == 1 else [(ys[1] - y) / (ys[1] - ys[0]), (y - ys[0]) / (ys[1] - ys[0])]
        corners = [(look.get((float(a), float(b), s_)), u * v) for a, u in zip(xs, wx) for b, v in zip(ys, wy)]
        if all(c is not None for c, _ in corners):
            src[n] = [(c, w) for c, w in corners if abs(w) > 1e-12]
        else:
            c = seeds[sh[seeds] == s_]
            if len(c):
                src[n] = [(int(c[np.argmin(np.hypot(Id[c] - x, Iq[c] - y) / scale)]), 1.0)]
    return seeds, np.nonzero(~seed)[0], src


def _sync(xp):
    if xp.t is not None and xp.dev.type == "cuda":
        xp.t.cuda.synchronize()


def check(path_in, backend="torch", device="cuda", n=2):
    """the first n items with the chosen backend and with numpy (CPU): flux linkages must agree to ~1e-9"""
    D = np.load(path_in, allow_pickle=False)
    sel = np.arange(min(n, len(D["item_shift"])))
    t0 = time.time()
    p1, r1, i1 = solve_items(D, XP(backend, device), sel, verbose=False)
    t1 = time.time() - t0
    t0 = time.time()
    p0, r0, i0 = solve_items(D, XP("numpy"), sel, verbose=False)
    t2 = time.time() - t0
    err = np.abs(p1 - p0).max() / np.abs(p0).max()
    print(f"check {backend} {device} vs numpy, {len(sel)} items: max rel diff psi {err:.2e}, Newton {i1} vs {i0}, "
          f"{t1:.1f} s vs {t2:.1f} s", flush=True)
    if err > 1e-6:
        raise SystemExit("backend check FAILED")
    return err


def run(path_in, path_out, backend="numpy", device="cpu", chunk=128, verbose=True, warm=True, reuse=1, lowp=False):
    """batch file (gpu_batch.prepare) -> per item psi_abc, residual, Newton iterations, time"""
    D = np.load(path_in, allow_pickle=False)
    xp = XP(backend, device)
    n = len(D["item_shift"])
    psi = np.zeros((n, 3))
    res = np.zeros(n)
    its = np.zeros(n, int)
    t_chunks = []
    t_all = time.time()
    if warm:
        seeds, rest, src = warm_order(D)
        stages = [(seeds, None), (rest, src)]
        A = {}
    else:
        stages = [(np.arange(n), None)]
    for idx, srcs in stages:
        for c0 in range(0, len(idx), chunk):
            sl = idx[c0:c0 + chunk]
            t0 = time.time()
            a0 = None
            if srcs is not None:
                z0 = np.zeros_like(next(iter(A.values())))
                a0 = np.stack([sum((w * A[c] for c, w in srcs[k]), z0) for k in sl])
            out = solve_items(D, xp, sl, verbose=verbose, a0=a0, return_a=warm, reuse=reuse, lowp=lowp)
            psi[sl], res[sl], its[sl] = out[:3]
            if warm and srcs is None:
                for k, a_ in zip(sl, out[3]):
                    A[k] = a_
            _sync(xp)
            t_chunks.append(time.time() - t0)
            if verbose:
                print(f"{'seeds' if warm and srcs is None else 'items'} {len(sl)}: {t_chunks[-1]:.1f} s, "
                      f"Newton max {its[sl].max()} mean {its[sl].mean():.1f}, max |r| {res[sl].max():.1e}", flush=True)
    t = time.time() - t_all
    mem = 0.0
    if xp.t is not None and xp.dev.type == "cuda":
        mem = xp.t.cuda.max_memory_allocated() / 2 ** 30
    np.savez(path_out, psi=psi, res=res, its=its, t=t, t_chunks=np.array(t_chunks), chunk=chunk,
             backend=backend, device=device, mem_gb=mem)
    prof = {k: v for k, v in PROF.items()}
    PROF.clear()
    if verbose:
        tt = sum(v for k, v in prof.items() if k != "factorisations")
        print("phases: " + ", ".join(f"{k} {v:.2f} s ({100 * v / max(tt, 1e-9):.0f} %)" for k, v in prof.items()
                                      if k != "factorisations") + f"; factorisations {int(prof.get('factorisations', 0))}",
              flush=True)
        print(f"{n} solves in {t:.1f} s ({t / n * 1e3:.1f} ms per solve, chunk {chunk}, warm {warm}, reuse {reuse}, fp32 {lowp}, "
              f"Newton mean {its.mean():.1f}), {backend} {device}"
              + (f", peak GPU memory {mem:.1f} GB" if mem else ""), flush=True)
    return psi, res, its, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--check", type=int, default=0, help="only compare the first N items against numpy")
    ap.add_argument("--cold", action="store_true", help="every item from zero (no warm start from seed items)")
    ap.add_argument("--reuse", type=int, default=1, help="Newton steps per Jacobian factorisation (1 = plain Newton)")
    ap.add_argument("--fp32", action="store_true", help="block inverses in float32 (inexact Newton; residual stays float64)")
    a = ap.parse_args()
    if a.check:
        check(a.batch, a.backend, a.device, a.check)
    else:
        run(a.batch, a.out, a.backend, a.device, a.chunk, warm=not a.cold, reuse=a.reuse, lowp=a.fp32)


if __name__ == "__main__":
    main()
