# -*- coding: utf-8 -*-
"""
Partial cells and implicit differentiation for the mesh-based reluctance network (mec/mbgrn.py).

1. Partial cells (laminate homogenisation)
   A cell holds an iron fraction f, a non-iron part (air and / or magnet, relative permeability mu_n) and the unit normal
   n of the iron / non-iron interface (from the sub-sampled material image). The cell is treated as a rank-1 laminate:
     flux along the interface   (parallel):  nu_par  = 1 / (f / nu_fe + (1 - f) / nu_n)
     flux across the interface  (series):    nu_perp = f nu_fe + (1 - f) nu_n
   and for a branch in direction t:  nu_t = (t.n)^2 nu_perp + (1 - (t.n)^2) nu_par   (t = theta / x or r / y).
   Saturation: the iron sees B_fe^2 = (B.m / f)^2 + (B.n)^2 (m = tangent of the interface): flux along a thin bridge is
   carried by its iron only. Pure cells (f = 0 or 1) give the isotropic model of mbgrn.py exactly.
   Newton uses the exact Jacobian of this residual (d nu_x / d B, d nu_y / d B).

2. Implicit differentiation (adjoint)
   r(a, f) = D^T (R(a, f) phi - F) - la I = 0. For an output J(a): solve Jac^T lambda = dJ/da, then
     dJ/df_c = -(D lambda o phi)^T dR/df_c,  dR/df_c = [Wx[:, c] dnu_x/df_c ; Wy[:, c] dnu_y/df_c]
   (normals held fixed). One extra sparse solve per output and operating point, whatever the number of cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from mec.mbgrn import MBGRN, NU0, newton, PolarProblem

F_MIN = 1e-3


@dataclass
class HomProblem(PolarProblem):
    f: np.ndarray = None          # [ny, nx] iron fraction
    nx_: np.ndarray = None        # interface normal, x (theta) component
    ny_: np.ndarray = None        # interface normal, y (r) component
    mu_n: np.ndarray = None       # relative permeability of the non-iron part

    def _iron(self, b2):
        if self.iron is None:
            return np.full_like(b2, NU0 / self.mur_iron), np.zeros_like(b2)
        return self.iron.nu(b2), self.iron.dnu_db2(b2)

    def nu_xy(self, bx, by, want_df=False):
        """branch reluctivities nu_x, nu_y per cell and their derivatives d/dBx, d/dBy (and d/df)"""
        f = self.f.ravel()
        nx, ny = self.nx_.ravel(), self.ny_.ravel()
        nun = NU0 / self.mu_n.ravel()
        n = len(f)
        nux, nuy = nun.copy(), nun.copy()
        d = {k: np.zeros(n) for k in ("xx", "xy", "yx", "yy", "fx", "fy")}
        ir = f > F_MIN
        if ir.any():
            fi, a, b = f[ir], nx[ir], ny[ir]
            mx, my = -b, a                                   # interface tangent
            Bn = bx[ir] * a + by[ir] * b
            Bm = bx[ir] * mx + by[ir] * my
            b2 = (Bm / fi) ** 2 + Bn ** 2
            nfe, dnfe = self._iron(b2)
            nn = nun[ir]
            par = 1.0 / (fi / nfe + (1 - fi) / nn)
            perp = fi * nfe + (1 - fi) * nn
            cx, cy = a ** 2, b ** 2
            nux[ir] = cx * perp + (1 - cx) * par
            nuy[ir] = cy * perp + (1 - cy) * par
            dpar = par ** 2 * fi / nfe ** 2                  # d par / d nu_fe
            dperp = fi
            gx = cx * dperp + (1 - cx) * dpar                # d nu_x / d nu_fe
            gy = cy * dperp + (1 - cy) * dpar
            db2x = 2 * Bm * mx / fi ** 2 + 2 * Bn * a
            db2y = 2 * Bm * my / fi ** 2 + 2 * Bn * b
            d["xx"][ir], d["xy"][ir] = gx * dnfe * db2x, gx * dnfe * db2y
            d["yx"][ir], d["yy"][ir] = gy * dnfe * db2x, gy * dnfe * db2y
            if want_df:
                db2f = -2 * Bm ** 2 / fi ** 3
                dpar_f = -par ** 2 * (1 / nfe - 1 / nn - fi * dnfe * db2f / nfe ** 2)
                dperp_f = nfe - nn + fi * dnfe * db2f
                d["fx"][ir] = cx * dperp_f + (1 - cx) * dpar_f
                d["fy"][ir] = cy * dperp_f + (1 - cy) * dpar_f
        return nux, nuy, d


class HomMBGRN(MBGRN):
    def __init__(self, P: HomProblem):
        super().__init__(P)
        nh = P.ny * P.nx
        self.Wx, self.Wy = self.W[:nh].tocsr(), self.W[nh:].tocsr()
        self.nh = nh

    def residual(self, a):
        bx, by = self.B(a)
        nux, nuy, d = self.P.nu_xy(bx, by)
        R = np.r_[self.Wx @ nux, self.Wy @ nuy]
        phi = self.D @ a
        return self.D.T @ (R * phi - self.F) - self.Iloop, (bx, by, R, phi, d)

    def jacobian(self, a, st):
        bx, by, R, phi, d = st
        J = self.D.T @ sp.diags(R) @ self.D
        Mx = self.Wx @ (sp.diags(d["xx"]) @ self.Gx + sp.diags(d["xy"]) @ self.Gy)
        My = self.Wy @ (sp.diags(d["yx"]) @ self.Gx + sp.diags(d["yy"]) @ self.Gy)
        J = J + self.D.T @ sp.diags(phi) @ sp.vstack([Mx, My])
        return J.tocsc()

    def solve(self, a0=None, tol=1e-8, maxit=40, verbose=False):
        return newton(self, a0, tol, maxit, verbose)

    def grad_f(self, a, dJda_list):
        """adjoint: list of dJ/da vectors -> list of dJ/df (per cell, flattened), normals held fixed"""
        bx, by = self.B(a)
        _, _, d = self.P.nu_xy(bx, by, want_df=True)
        r, st = self.residual(a)
        lu = spl.splu(self.jacobian(a, st).T.tocsc())
        phi = st[3]
        out = []
        for g in dJda_list:
            lam = lu.solve(np.asarray(g, float))
            w = (self.D @ lam) * phi
            out.append(-(self.Wx.T @ w[:self.nh]) * d["fx"] - (self.Wy.T @ w[self.nh:]) * d["fy"])
        return out
