"""
(Copied from IM/imqd/fem.py, now IM/imdq/fem.py; IPMSM extension: permanent magnets, rotor mesh mat 2 = magnet with remanence
vector Brvec per element, linear with mu_r; load f_i = nu_m (Br_x c_i - Br_y b_i) / 2 per element.)

2-D nonlinear magnetostatic FE (first-order triangles, A_z formulation) on one pole-pair
sector with periodic edges and a sliding band in the air gap.

    curl(nu curl A) = J ,   A = 0 on the stator outer and rotor inner circles

Per rotor position the band between r1 and r2 is re-triangulated (2*Nb triangles); the
stator and rotor meshes never change, so their element matrices are computed once.

Conductor regions carry uniform current density (stator coil sides, rotor bar segments).
With the region "averaging" matrix B (ndof x nreg, B[:, r] = load of 1 A in region r),
    nodal load        b = B @ I_region
    region flux       lambda_r = L_stack * mean_r(A) = L_stack * (B.T @ A)_r
so that inductances are L_stack * B.T K^-1 B (symmetric) - Part II eq. 15-20.

Newton (Part II eq. 12-14) gives the Hessian H(A0) = dg/dA used for incremental
inductances; freezing nu at A0 gives apparent (secant) inductances. One sparse LU
factorisation serves all unit excitations (n*nseg + 3 right-hand sides).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .materials import NU0


def _grad(P):
    """P (T,3,2) -> b, c (T,3), area (T,)  (A = sum (a + b x + c y)/(2 Delta))"""
    x, y = P[..., 0], P[..., 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    s = np.sign(area2)
    return b * s[:, None], c * s[:, None], 0.5 * np.abs(area2)


class SectorFE:
    def __init__(self, geo, mat_stator, mat_rotor, linear: bool = False, mur_pm: float = 1.05):
        self.geo = geo
        self.mur_pm = mur_pm
        self.mat_s, self.mat_r = mat_stator, mat_rotor
        self.linear = linear
        st, rt = geo.stator, geo.rotor
        Vs, Vr = len(st.nodes), len(rt.nodes)
        self.Vs, self.Vr = Vs, Vr
        # ---------------- dof numbering --------------------------------
        nodemap = np.arange(Vs + Vr)
        nodemap[st.per_slave] = st.per_master
        nodemap[Vs + rt.per_slave] = Vs + rt.per_master
        diri = np.zeros(Vs + Vr, bool)
        diri[st.dirichlet] = True
        diri[Vs + rt.dirichlet] = True
        diri |= diri[nodemap]
        master = nodemap == np.arange(Vs + Vr)
        free = master & ~diri
        dof_of_master = -np.ones(Vs + Vr, int)
        dof_of_master[free] = np.arange(free.sum())
        self.dof = dof_of_master[nodemap]          # -1 for Dirichlet
        self.dof[diri] = -1
        self.ndof = int(free.sum())
        # ---------------- fixed elements (stator + rotor) ----------------
        self.tri_s = st.tris
        self.tri_r = rt.tris + Vs
        bs, cs, As = _grad(st.nodes[st.tris])
        br, cr, Ar = _grad(rt.nodes[rt.tris])
        self.b_fix = np.r_[bs, br]
        self.c_fix = np.r_[cs, cr]
        self.area_fix = np.r_[As, Ar]
        self.tri_fix = np.r_[self.tri_s, self.tri_r]
        Tst = len(st.tris)
        self.Tfix = len(self.tri_fix)
        # material per element: 0 air/conductor, 1 stator iron, 2 rotor iron
        self.mtype = np.zeros(self.Tfix, int)
        self.mtype[:Tst][st.mat == 1] = 1
        self.mtype[Tst:][rt.mat == 1] = 2
        self.mtype[Tst:][rt.mat == 2] = 3                 # permanent magnet (linear, mu_r = mur_pm)
        self.iron_idx = np.flatnonzero((self.mtype == 1) | (self.mtype == 2))   # iron (stator first, then rotor)
        self.pm_idx = np.flatnonzero(self.mtype == 3)
        # ---------------- band ring nodes -------------------------------
        Nb = geo.Nb
        self.Nb = Nb
        self.band_out = st.band_nodes[:Nb]                 # stator side, r2, angle j*S/Nb
        self.band_in = Vs + rt.band_nodes[:Nb]             # rotor side, r1, angle k*S/Nb (+ rotation)
        # ---------------- conductor load / averaging matrices -----------
        self.Bs_coil = self._region_matrix(self.tri_s, As, st.cond, len(st.cond_area), st.cond_area)
        self.Br = self._region_matrix(self.tri_r, Ar, rt.cond, len(rt.cond_area), rt.cond_area)
        self.Bs = self.Bs_coil @ sp.csr_matrix(geo.coil_wind / geo.Npcp)   # per phase current
        self.L = geo.L
        # ---------------- permanent-magnet load vector (rotor frame, independent of the position) ------------
        Brv = getattr(rt, "Brvec", None)
        self.b_pm = np.zeros(self.ndof)
        self.Brvec = np.zeros((self.Tfix, 2))
        if Brv is not None and np.any(rt.mat == 2):
            self.Brvec[Tst:] = Brv
            sel = np.flatnonzero(rt.mat == 2)
            nu_m = NU0 / mur_pm
            fe = nu_m * (Brv[sel, 0:1] * cr[sel] - Brv[sel, 1:2] * br[sel]) / 2.0      # (n, 3)
            d = self.dof[self.tri_r[sel]]
            ok = d >= 0
            np.add.at(self.b_pm, d[ok], fe[ok])
        self.pm_scale = 1.0          # Br(T) / Br(ref), set per call
        self._fix_pattern()
        self.phi = None
        self.b2_init = 2.0      # initial guess: nu at |B| = 1.41 T
        self.permc = "COLAMD"
        self.solver = "superlu"  # or "pardiso" (pip install pypardiso; falls back to SuperLU)

    # ------------------------------------------------------------------
    def _lu(self, M):
        if self.solver == "pardiso":
            try:
                return _PardisoLU(M)
            except Exception as e:  # pragma: no cover - optional backend
                print(f"[fem] pardiso unavailable ({e}); using SuperLU")
                self.solver = "superlu"
        return splu(M.tocsc(), permc_spec=self.permc)

    def _region_matrix(self, tri, area, cond, nreg, reg_area):
        sel = cond >= 0
        rows, cols, vals = [], [], []
        for a in range(3):
            d = self.dof[tri[sel, a]]
            ok = d >= 0
            rows.append(d[ok])
            cols.append(cond[sel][ok])
            vals.append((area[sel] / 3 / reg_area[cond[sel]])[ok])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.ndof, nreg))

    def _fix_pattern(self):
        T = self.tri_fix
        d = self.dof[T]
        Ke = (self.b_fix[:, :, None] * self.b_fix[:, None, :] + self.c_fix[:, :, None] * self.c_fix[:, None, :]) \
            / (4 * self.area_fix)[:, None, None]
        self.Ke_fix = Ke
        self.d_fix = d

    # ------------------------------------------------------------------
    def set_position(self, phi_mech: float):
        """rotor rotated by phi_mech [rad, mechanical] w.r.t. the mesh frame; builds the band."""
        if self.phi is not None and abs(phi_mech - self.phi) < 1e-15:
            return
        geo = self.geo
        S, Nb = geo.S, self.Nb
        dA = S / Nb
        a_out = np.arange(Nb) * dA
        a_in = (np.arange(Nb) * dA + phi_mech) % S
        o_in = np.argsort(a_in)
        a_in_s = a_in[o_in]
        # zipper triangulation between the two rings (periodic)
        i = j = 0
        tris, coords = [], []
        ai = lambda k: a_in_s[k % Nb] + S * (k // Nb)
        ao = lambda k: a_out[k % Nb] + S * (k // Nb)
        # start at the first inner node and the outer node just before it
        while i < Nb or j < Nb:
            if j >= Nb or (i < Nb and ai(i + 1) < ao(j + 1)):
                tris.append((("i", i), ("o", j), ("i", i + 1)))
                i += 1
            else:
                tris.append((("i", i), ("o", j), ("o", j + 1)))
                j += 1
        nodes_g, P = [], []
        r1, r2 = geo.r1, geo.r2
        for t in tris:
            ids, pts = [], []
            for kind, k in t:
                if kind == "i":
                    ids.append(self.band_in[o_in[k % Nb]])
                    a = ai(k)
                    pts.append((r1 * np.cos(a), r1 * np.sin(a)))
                else:
                    ids.append(self.band_out[k % Nb])
                    a = ao(k)
                    pts.append((r2 * np.cos(a), r2 * np.sin(a)))
            nodes_g.append(ids)
            P.append(pts)
        T = np.array(nodes_g)
        P = np.array(P)
        b, c, A = _grad(P)
        self.tri_band, self.b_band, self.c_band, self.area_band = T, b, c, A
        self.P_band = P
        Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * A)[:, None, None]
        # assemble constant part: band (air) + preallocate pattern
        d_all = np.r_[self.d_fix, self.dof[T]]
        Ke_all = np.r_[self.Ke_fix, Ke]
        self.Ke_all, self.d_all = Ke_all, d_all
        ii = np.repeat(d_all, 3, axis=1).reshape(-1)
        jj = np.tile(d_all, (1, 3)).reshape(-1)
        mask = (ii >= 0) & (jj >= 0)
        self._mask = mask
        # sum-duplicates mapping for fast re-assembly
        key = ii[mask].astype(np.int64) * self.ndof + jj[mask]
        uk, inv = np.unique(key, return_inverse=True)
        self._inv, self._nnz_keys = inv, uk
        Mc = sp.csc_matrix((np.ones(len(uk)), (uk // self.ndof, uk % self.ndof)), shape=(self.ndof,) * 2)
        Mc.sort_indices()
        coo = Mc.tocoo()
        order_key = coo.row.astype(np.int64) * self.ndof + coo.col
        self._pattern = Mc
        self._data_order = np.searchsorted(uk, order_key)
        self.phi = phi_mech

    def _assemble(self, w_elem, extra=None):
        """sparse matrix sum_e w_e Ke (+ extra (T,3,3) element matrices)."""
        Ke = self.Ke_all * w_elem[:, None, None]
        if extra is not None:
            Ke = Ke + extra
        vals = Ke.reshape(-1)[self._mask]
        acc = np.bincount(self._inv, weights=vals, minlength=len(self._nnz_keys))
        M = self._pattern.copy()
        M.data = acc[self._data_order]
        return M

    # ------------------------------------------------------------------
    def element_B2(self, A):
        Af = np.r_[A, 0.0][self.d_all]          # dof -1 -> appended zero
        b = np.r_[self.b_fix, self.b_band]
        c = np.r_[self.c_fix, self.c_band]
        area = np.r_[self.area_fix, self.area_band]
        Bx = (c * Af).sum(1) / (2 * area)
        By = -(b * Af).sum(1) / (2 * area)
        return Bx, By, area, Af

    def _nu(self, b2):
        T = len(b2)
        nu = np.full(T, NU0)
        dnu = np.zeros(T)
        mt = np.r_[self.mtype, np.zeros(len(self.tri_band), int)]
        nu[mt == 3] = NU0 / self.mur_pm
        for code, mat in ((1, self.mat_s), (2, self.mat_r)):
            sel = mt == code
            if self.linear:
                nu[sel] = mat.nu_init
            else:
                nu[sel] = mat.nu(b2[sel])
                dnu[sel] = mat.dnu_db2(b2[sel])
        return nu, dnu

    def rhs(self, i_s=None, i_reg=None):
        b = self.pm_scale * self.b_pm.copy()
        if i_s is not None:
            b += self.Bs @ np.asarray(i_s, float)
        if i_reg is not None and self.Br.shape[1]:
            b += self.Br @ np.asarray(i_reg, float)
        return b

    def magnet_H_par(self, sol):
        """field strength along the magnetization in every magnet element [A/m] (negative = demagnetizing),
        H = nu_m (B - Br): H_par = nu_m (B . m - |Br|)"""
        i = self.pm_idx
        Br = self.pm_scale * self.Brvec[i]
        nb = np.hypot(Br[:, 0], Br[:, 1])
        m = Br / nb[:, None]
        Bpar = sol["Bx"][i] * m[:, 0] + sol["By"][i] * m[:, 1]
        return NU0 / self.mur_pm * (Bpar - nb), self.area_fix[i]

    def _jacobian(self, A, nu, dnu):
        Bx, By, area, Af = self.element_B2(A)
        KA = np.einsum("tij,tj->ti", self.Ke_all, Af)
        extra = (2 * dnu / area)[:, None, None] * KA[:, :, None] * KA[:, None, :]
        return self._assemble(nu, extra)

    def solve(self, phi_mech, i_s, i_reg, A0=None, tol=1e-8, maxit=60, verbose=False, keep_jac=False):
        """nonlinear magnetostatic solution (Newton, Part II eq. 12-13).
        Returns dict(A, nu, dnu, Bx, By, it, res[, lu_inc]); with keep_jac the LU of the
        Hessian H(A0) (eq. 13-14) is kept for the incremental inductances."""
        self.set_position(phi_mech)
        rhs = self.rhs(i_s, i_reg)
        nrm = np.linalg.norm(rhs) + 1e-30
        if self.linear:
            nu, dnu = self._nu(np.zeros(self.Tfix + len(self.tri_band)))
            lu = self._lu(self._assemble(nu))
            A = lu.solve(rhs)
            Bx, By, area, Af = self.element_B2(A)
            out = dict(A=A, nu=nu, dnu=dnu, Bx=Bx, By=By, it=0, res=0.0, phi=phi_mech)
            out["lu_frozen"] = lu
            if keep_jac:
                out["lu_inc"] = lu
            return out
        if A0 is None:
            nu, _ = self._nu(np.full(self.Tfix + len(self.tri_band), self.b2_init))
            A = self._lu(self._assemble(nu)).solve(rhs)
        else:
            A = A0.copy()
        res = np.inf
        for it in range(maxit):
            Bx, By, area, Af = self.element_B2(A)
            nu, dnu = self._nu(Bx ** 2 + By ** 2)
            r = self._assemble(nu) @ A - rhs
            res = np.linalg.norm(r) / nrm
            if verbose:
                print(f"   newton {it}: |r|/|b| = {res:.2e}")
            if res < tol:
                break
            dA = self._lu(self._jacobian(A, nu, dnu)).solve(-r)
            step = 1.0          # damped update (backtracking on the residual norm)
            for _ in range(8):
                An = A + step * dA
                Bx, By, _, _ = self.element_B2(An)
                nun, _ = self._nu(Bx ** 2 + By ** 2)
                rn = np.linalg.norm(self._assemble(nun) @ An - rhs) / nrm
                if rn < res or step < 0.05:
                    break
                step *= 0.5
            A = An
        Bx, By, area, Af = self.element_B2(A)
        nu, dnu = self._nu(Bx ** 2 + By ** 2)
        out = dict(A=A, nu=nu, dnu=dnu, Bx=Bx, By=By, it=it, res=res, phi=phi_mech)
        if keep_jac:
            out["lu_inc"] = self._lu(self._jacobian(A, nu, dnu))
        return out

    # ------------------------------------------------------------------
    def fluxes(self, A):
        """rotor region fluxes [Wb] and stator phase fluxes per sector [Wb]."""
        return self.L * (self.Br.T @ A), self.L * (self.Bs.T @ A)

    def inductances(self, sol, kind="frozen", stator_too=False):
        """kind='frozen' -> apparent L (Part II eq. 15); 'incremental' -> dlambda/di (eq. 20).
        Returns L_seg_seg (N x N), L_seg_s (N x 3) [, L_s_s (3x3) per sector]."""
        A = sol["A"]
        if kind == "frozen":
            lu = sol["lu_frozen"] if "lu_frozen" in sol else self._lu(self._assemble(sol["nu"]))
        elif "lu_inc" in sol:
            lu = sol["lu_inc"]
        else:
            lu = self._lu(self._jacobian(A, sol["nu"], sol["dnu"]))
        RHS = sp.hstack([self.Br, self.Bs]).toarray()
        X = lu.solve(RHS)
        N = self.Br.shape[1]
        Lrr = self.L * (self.Br.T @ X[:, :N])
        Lrs = self.L * (self.Br.T @ X[:, N:])
        Lrr = 0.5 * (Lrr + Lrr.T)
        if stator_too:
            Lss = self.L * (self.Bs.T @ X[:, N:])
            return Lrr, Lrs, Lss
        return Lrr, Lrs

    def torque(self, sol):
        """Arkkio torque on the rotor, whole machine [Nm] (positive = +theta)."""
        T = len(self.tri_fix)
        Bx, By = sol["Bx"][T:], sol["By"][T:]
        P = self.P_band.mean(1)
        th = np.arctan2(P[:, 1], P[:, 0])
        r = np.hypot(P[:, 0], P[:, 1])
        Br = Bx * np.cos(th) + By * np.sin(th)
        Bt = -Bx * np.sin(th) + By * np.cos(th)
        geo = self.geo
        integ = np.sum(r * Br * Bt * self.area_band)
        return geo.p * self.L * NU0 * integ / (geo.r2 - geo.r1)

    def stator_flux_full(self, A):
        """phase flux linkages of the whole machine [Wb] (sector value x p)."""
        return self.geo.p * self.L * (self.Bs.T @ A)


class _PardisoLU:  # pragma: no cover - optional backend, needs pypardiso (Intel MKL)
    def __init__(self, M):
        import pypardiso
        self.M = sp.csr_matrix(M)
        self.ps = pypardiso.PyPardisoSolver(mtype=11)
        self.ps.factorize(self.M)

    def solve(self, b):
        return self.ps.solve(self.M, np.asarray(b, float))
