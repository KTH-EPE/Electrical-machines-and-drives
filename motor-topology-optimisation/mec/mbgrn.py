# -*- coding: utf-8 -*-
"""
Mesh-based generated reluctance network (MBGRN) on a regular grid, mesh-flux formulation, with saturation,
and a reference P1 finite-element solver on the same vertices (each cell split into two triangles).

Method: S. Yang et al., CES TEMS 5(2) 2021 (rectangular elements) and H. Diab et al., CES TEMS 7(1) 2023
(triangular elements; their MATLAB codes were used to check the branch reluctances, the PM MMF sources and the
boundary conditions). Here it is written for any material image instead of region-by-region code:

  cells      ny x nx, sizes dy[i] x dx[j]; a material per cell: reluctivity nu (air, iron B-H, magnet nu0/mu_r),
             remanence vector (Brx, Bry), current density Jz
  network    a node at every cell centre, four half-branches to the side mid-points (rectangular element);
             branch between two neighbouring cells = two half-reluctances in series, e.g. horizontal
             R = nu_a dx_a / 2 / (dy la) + nu_b dx_b / 2 / (dy la)
  mesh flux  one loop around every grid vertex; loop flux = la * A_z(vertex). Branch flux = difference of the
             two loops on either side (phi_x = la dA/dy * dy, phi_y = -la dA/dx * dx). Boundary rows (y = 0, y = H):
             loop flux 0 (flux parallel to the boundary). x: periodic or anti-periodic (one pole).
  equations  sum over the loop of (R_b phi_b - F_b) = enclosed current, F_b = PM MMF of the branch
             (nu_pm Br . t_b x length, eq. (8) of Diab et al. with cos(theta) = Br . t_b / |Br|).
  saturation nu of a cell from |B| of the cell (mean of the two edge fluxes in each direction); Newton with the exact
             Jacobian of this residual and a backtracking line search.

The MBGRN system is a 5-point finite-volume discretisation of the A_z formulation (Demenko et al. 2010 show the
equivalence of network and finite-integration formulations), so the reference FE on the same grid isolates the
difference between the two discretisations; on a refined grid it is the "truth".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0


# ---------------------------------------------------------------------------- problem definition
@dataclass
class Problem:
    dx: np.ndarray                 # [nx] cell widths [m]
    dy: np.ndarray                 # [ny] cell heights [m]
    mat: np.ndarray                # [ny, nx] int: 0 air, 1 iron, 2 magnet
    Brx: np.ndarray                # [ny, nx] remanence [T]
    Bry: np.ndarray
    Jz: np.ndarray                 # [ny, nx] current density [A/m2]
    la: float = 1.0                # active length [m]
    mur_pm: float = 1.0
    iron: object = None            # material with nu(b2), dnu_db2(b2); None -> linear mur_iron
    mur_iron: float = 7500.0
    anti: bool = True              # anti-periodic in x (one pole)
    info: dict = field(default_factory=dict)

    @property
    def ny(self):
        return len(self.dy)

    @property
    def nx(self):
        return len(self.dx)

    def refine(self, k):
        """every cell split into k x k equal cells"""
        r = lambda Z: np.kron(Z, np.ones((k, k), dtype=Z.dtype))
        return Problem(np.repeat(self.dx / k, k), np.repeat(self.dy / k, k), r(self.mat), r(self.Brx), r(self.Bry),
                       r(self.Jz), self.la, self.mur_pm, self.iron, self.mur_iron, self.anti, dict(self.info))

    def nu_cells(self, b2):
        b2 = np.asarray(b2).reshape(self.mat.shape)
        nu = np.full(self.mat.shape, NU0)
        nu[self.mat == 2] = NU0 / self.mur_pm
        ir = self.mat == 1
        nu[ir] = self.iron.nu(b2[ir]) if self.iron is not None else NU0 / self.mur_iron
        return nu

    def dnu_cells(self, b2):
        b2 = np.asarray(b2).reshape(self.mat.shape)
        d = np.zeros(self.mat.shape)
        if self.iron is not None:
            ir = self.mat == 1
            d[ir] = self.iron.dnu_db2(b2[ir])
        return d

    def x_edges(self):
        return np.r_[0.0, np.cumsum(self.dx)]

    def y_edges(self):
        return np.r_[0.0, np.cumsum(self.dy)]

    def metric(self, I, J):
        """per cell (I row, J column): half-branch reluctance factors (x 1/nu), MMF half lengths, area, and the
        widths that turn the edge fluxes into B. Cartesian here; PolarProblem overrides it."""
        dx, dy, la = self.dx[J], self.dy[I], self.la
        return dict(hx=dx / 2 / (dy * la), hy=dy / 2 / (dx * la), lx=dx / 2, ly=dy / 2, area=dx * dy,
                    wx=dy, wy_lo=dx, wy_hi=dx)


@dataclass
class PolarProblem(Problem):
    """polar grid: x = theta [rad], y = r; annular-sector cells (radial reluctance nu ln(r2/r1) / (dtheta la))"""
    r_edges: np.ndarray = None

    def metric(self, I, J):
        r1, r2 = self.r_edges[I], self.r_edges[I + 1]
        dth, la = self.dx[J], self.la
        L = np.log(r2 / r1)
        return dict(hx=(dth / 2) / (la * L), hy=(L / 2) / (dth * la),
                    lx=(r2 - r1) / L * dth / 2, ly=(r2 - r1) / 2, area=(r2 ** 2 - r1 ** 2) * dth / 2,
                    wx=r2 - r1, wy_lo=r1 * dth, wy_hi=r2 * dth)


# ---------------------------------------------------------------------------- vertex numbering
class Vertices:
    """unknowns: vertex rows 1..ny-1, columns 0..nx-1; column nx = column 0 (x sign -1 if anti-periodic);
    rows 0 and ny are Dirichlet (A = 0)"""

    def __init__(self, P: Problem):
        self.P = P
        self.ny, self.nx = P.ny, P.nx
        self.n = (self.ny - 1) * self.nx
        self.s_wrap = -1.0 if P.anti else 1.0

    def idx(self, i, j):
        """arrays i (0..ny), j (0..nx) -> (index or -1, sign)"""
        i, j = np.asarray(i), np.asarray(j)
        sgn = np.where(j == self.nx, self.s_wrap, 1.0)
        jj = np.where(j == self.nx, 0, j)
        ok = (i >= 1) & (i <= self.ny - 1)
        return np.where(ok, (i - 1) * self.nx + jj, -1), np.where(ok, sgn, 0.0)

    def op(self, rows, terms, nrow):
        """sparse operator: rows [m]; terms = list of (i, j, coef) arrays (vertex i, j, coefficient per row)"""
        R, C, V = [], [], []
        for i, j, c in terms:
            k, s = self.idx(i, j)
            m = k >= 0
            R.append(rows[m]); C.append(k[m]); V.append((c * s)[m])
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(nrow, self.n))

    def full(self, a):
        """unknown vector -> A on all (ny+1) x (nx+1) vertices"""
        A = np.zeros((self.ny + 1, self.nx + 1))
        A[1:self.ny, :self.nx] = a.reshape(self.ny - 1, self.nx)
        A[:, self.nx] = self.s_wrap * A[:, 0]
        return A


# ---------------------------------------------------------------------------- MBGRN
class MBGRN:
    def __init__(self, P: Problem):
        self.P, V = P, Vertices(P)
        self.V = V
        ny, nx, dx, dy, la = P.ny, P.nx, P.dx, P.dy, P.la
        I, Jc = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        I, Jc = I.ravel(), Jc.ravel()
        ncell = ny * nx
        cell = lambda i, j: i * nx + np.mod(j, nx)
        # horizontal branches: cell (i, j) -> (i, j+1), one per cell (the last one crosses the x boundary)
        M = P.metric(I, Jc)                                    # per cell, flattened in cell order
        nh = ncell
        rows = np.arange(nh)
        Dh = V.op(rows, [(I + 1, Jc + 1, la * np.ones(nh)), (I, Jc + 1, -la * np.ones(nh))], nh)
        a_, b_ = cell(I, Jc), cell(I, Jc + 1)
        wa, wb = M["hx"][a_], M["hx"][b_]
        sb = np.where(Jc + 1 == nx, V.s_wrap, 1.0)            # remanence of the virtual neighbour across the boundary
        # vertical branches: cell (i, j) -> (i+1, j), i = 0..ny-2
        m = I < ny - 1
        Iv, Jv = I[m], Jc[m]
        nv = len(Iv)
        Dv = V.op(np.arange(nv), [(Iv + 1, Jv + 1, -la * np.ones(nv)), (Iv + 1, Jv, la * np.ones(nv))], nv)
        va, vb = cell(Iv, Jv), cell(Iv + 1, Jv)
        wva, wvb = M["hy"][va], M["hy"][vb]
        self.D = sp.vstack([Dh, Dv]).tocsr()
        nb = nh + nv
        self.W = sp.csr_matrix((np.r_[wa, wb, wva, wvb], (np.r_[np.arange(nh), np.arange(nh), nh + np.arange(nv), nh + np.arange(nv)],
                                                            np.r_[a_, b_, va, vb])), shape=(nb, ncell))
        # PM MMF per branch: nu_pm Br . t x half length, both halves (sign of the virtual cell for the wrap branch)
        nupm = NU0 / P.mur_pm
        brx, bry = P.Brx.ravel(), P.Bry.ravel()
        Fh = nupm * (brx[a_] * M["lx"][a_] + sb * brx[b_] * M["lx"][b_])
        Fv = nupm * (bry[va] * M["ly"][va] + bry[vb] * M["ly"][vb])
        self.F = np.r_[Fh, Fv]
        # enclosed current per loop: quarter of each adjacent cell (vertex (i, j) touches cells (i-1..i, j-1..j))
        area = M["area"] * P.Jz.ravel() / 4
        Iloop = np.zeros(V.n)
        for di in (0, 1):
            for dj in (0, 1):
                k, s = V.idx(I + di, Jc + dj)
                ok = k >= 0
                np.add.at(Iloop, k[ok], (s * area)[ok])
        # D carries la (phi = la D a), so the loop equation C^T (R phi - F) = I becomes D^T (R phi - F) = la I
        self.Iloop = la * Iloop
        # cell B from vertex A (mean of the two edge fluxes per direction)
        c = np.arange(ncell)
        wx, wlo, whi = M["wx"], M["wy_lo"], M["wy_hi"]
        self.Gx = V.op(c, [(I + 1, Jc, 0.5 / wx), (I + 1, Jc + 1, 0.5 / wx), (I, Jc, -0.5 / wx), (I, Jc + 1, -0.5 / wx)], ncell)
        self.Gy = V.op(c, [(I, Jc + 1, -0.5 / wlo), (I + 1, Jc + 1, -0.5 / whi), (I, Jc, 0.5 / wlo), (I + 1, Jc, 0.5 / whi)], ncell)
        self.area = M["area"]

    def B(self, a):
        return self.Gx @ a, self.Gy @ a

    def residual(self, a):
        bx, by = self.B(a)
        nu = self.P.nu_cells(bx ** 2 + by ** 2).ravel()
        R = self.W @ nu
        phi = self.D @ a
        return self.D.T @ (R * phi - self.F) - self.Iloop, (bx, by, nu, R, phi)

    def jacobian(self, a, st):
        bx, by, nu, R, phi = st
        J = self.D.T @ sp.diags(R) @ self.D
        if self.P.iron is not None:
            dnu = self.P.dnu_cells(bx ** 2 + by ** 2).ravel()
            dB2 = 2 * (sp.diags(bx) @ self.Gx + sp.diags(by) @ self.Gy)
            J = J + self.D.T @ sp.diags(phi) @ self.W @ sp.diags(dnu) @ dB2
        return J.tocsc()

    def solve(self, a0=None, tol=1e-6, maxit=40, verbose=False):
        return newton(self, a0, tol, maxit, verbose)


# ---------------------------------------------------------------------------- reference P1 FE
class FE:
    def __init__(self, P: Problem):
        self.P, V = P, Vertices(P)
        self.V = V
        ny, nx, dx, dy, la = P.ny, P.nx, P.dx, P.dy, P.la
        I, Jc = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        I, Jc = I.ravel(), Jc.ravel()
        ncell = ny * nx
        # two triangles per cell, diagonal (i, j) - (i+1, j+1); local coordinates of the cell corners
        x0, x1, y0, y1 = np.zeros(ncell), dx[Jc], np.zeros(ncell), dy[I]
        tris = [((I, Jc, x0, y0), (I, Jc + 1, x1, y0), (I + 1, Jc + 1, x1, y1)),
                ((I, Jc, x0, y0), (I + 1, Jc + 1, x1, y1), (I + 1, Jc, x0, y1))]
        self.cellof = np.r_[np.arange(ncell), np.arange(ncell)]
        nt = 2 * ncell
        Gx_rows, Gy_rows = [], []
        area = np.zeros(nt)
        self.vtx = []
        for t, tri in enumerate(tris):
            (ia, ja, xa, ya), (ib, jb, xb, yb), (ic, jc, xc, yc) = tri
            det = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
            area[t * ncell:(t + 1) * ncell] = det / 2
            # grad N = (b, c) / det, with b_k = y_{k+1} - y_{k+2}, c_k = x_{k+2} - x_{k+1}
            bs = [(yb - yc), (yc - ya), (ya - yb)]
            cs = [(xc - xb), (xa - xc), (xb - xa)]
            for (iv, jv), b, c in zip(((ia, ja), (ib, jb), (ic, jc)), bs, cs):
                Gx_rows.append((t, iv, jv, c / det))      # Bx = dA/dy
                Gy_rows.append((t, iv, jv, -b / det))     # By = -dA/dx
        rows = lambda t: t * ncell + np.arange(ncell)
        self.Gx = sum(V.op(rows(t), [(iv, jv, cf)], nt) for t, iv, jv, cf in Gx_rows).tocsr()
        self.Gy = sum(V.op(rows(t), [(iv, jv, cf)], nt) for t, iv, jv, cf in Gy_rows).tocsr()
        self.area = area * la                        # triangle volume (area x la)
        brx = np.r_[P.Brx.ravel(), P.Brx.ravel()]
        bry = np.r_[P.Bry.ravel(), P.Bry.ravel()]
        nupm = NU0 / P.mur_pm
        # magnet source: int nu_pm Br . B(N_k); current: int J N_k = J area / 3 per vertex
        self.f_pm = self.Gx.T @ (self.area * nupm * brx) + self.Gy.T @ (self.area * nupm * bry)
        jz = np.r_[P.Jz.ravel(), P.Jz.ravel()] * self.area / 3
        Ivec = np.zeros(V.n)
        for t, tri in enumerate(tris):
            for (iv, jv, _, _) in tri:
                k, s = V.idx(iv, jv)
                ok = k >= 0
                np.add.at(Ivec, k[ok], (s * jz[rows(t)])[ok])
        self.Iloop = Ivec
        self.mat_t = np.r_[P.mat.ravel(), P.mat.ravel()]

    def B(self, a):
        return self.Gx @ a, self.Gy @ a

    def _nu(self, b2):
        P = self.P
        nu = np.full(b2.shape, NU0)
        nu[self.mat_t == 2] = NU0 / P.mur_pm
        ir = self.mat_t == 1
        nu[ir] = P.iron.nu(b2[ir]) if P.iron is not None else NU0 / P.mur_iron
        return nu

    def residual(self, a):
        bx, by = self.B(a)
        nu = self._nu(bx ** 2 + by ** 2)
        r = self.Gx.T @ (self.area * nu * bx) + self.Gy.T @ (self.area * nu * by) - self.f_pm - self.Iloop
        return r, (bx, by, nu)

    def jacobian(self, a, st):
        bx, by, nu = st
        K = self.Gx.T @ sp.diags(self.area * nu) @ self.Gx + self.Gy.T @ sp.diags(self.area * nu) @ self.Gy
        if self.P.iron is not None:
            d = np.zeros_like(nu)
            ir = self.mat_t == 1
            d[ir] = self.P.iron.dnu_db2(bx[ir] ** 2 + by[ir] ** 2)
            G = sp.diags(bx) @ self.Gx + sp.diags(by) @ self.Gy
            K = K + G.T @ sp.diags(2 * self.area * d) @ G
        return K.tocsc()

    def solve(self, a0=None, tol=1e-6, maxit=40, verbose=False):
        return newton(self, a0, tol, maxit, verbose)

    def cell_B(self, a):
        """cell-centre B (mean of the two triangles)"""
        bx, by = self.B(a)
        n = len(bx) // 2
        return 0.5 * (bx[:n] + bx[n:]), 0.5 * (by[:n] + by[n:])


# ---------------------------------------------------------------------------- Newton
def newton(model, a0, tol, maxit, verbose):
    t0 = time.time()
    a = np.zeros(model.V.n) if a0 is None else a0.copy()
    r, st = model.residual(a)
    r0 = max(np.linalg.norm(model.Iloop) + np.linalg.norm(model.D.T @ model.F if hasattr(model, "D") else model.f_pm), 1e-30)
    hist = [np.linalg.norm(r) / r0]
    it = 0
    for it in range(1, maxit + 1):
        if hist[-1] < tol:
            it -= 1
            break
        da = spl.spsolve(model.jacobian(a, st), -r)
        lam = 1.0
        for _ in range(12):
            an = a + lam * da
            rn, stn = model.residual(an)
            if np.linalg.norm(rn) / r0 < (1 - 1e-4 * lam) * hist[-1] or lam < 1e-3:
                break
            lam *= 0.5
        a, r, st = an, rn, stn
        hist.append(np.linalg.norm(r) / r0)
        if verbose:
            print(f"   it {it}: |r| {hist[-1]:.2e}  step {lam:.3g}", flush=True)
    return dict(a=a, it=it, res=hist[-1], hist=hist, t=time.time() - t0, n=model.V.n)
