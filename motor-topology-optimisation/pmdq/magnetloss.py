# -*- coding: utf-8 -*-
"""
Eddy-current loss in the magnets from one sixth of the electrical period (PMMachine.sixth).

Idea (the IPMSM counterpart of the imdq cage model)
    In the rotor frame the field repeats every T/6, so the magnets see harmonics at h = 6 m f_e (m = 1, 2, ...;
    stator slotting 72 / 8: 18 f_e and 36 f_e dominate).  Each magnet element is a 'virtual segment' carrying a
    uniform axial current density J_e (the imdq bar segments, one per element); the segments of one magnet are
    joined at both ends without resistance (2-D: infinitely long magnet), so the magnet carries no net current:
        J_e = -sigma dA_e/dt + sigma v_m,        sum_e area_e J_e = 0  over magnet m
    (A_e = element mean of A, v_m = axial voltage per metre of magnet m).  The stator winding is current-fed, so it
    carries no current at these harmonics (open circuit).

Two levels
    'rl'       resistance limited: A = A0 from the magnetostatic solutions (no reaction field):
               J_e = -j w sigma (A0_e - <A0>_m).  Exact for magnets much smaller than the skin depth.
    'reaction' the reaction of the eddy currents is included (cf. imdq delta-i): per harmonic the complex system
                   (K + j w sigma P' D P) a - sigma P' D E v = -j w sigma P' D P A0
                   -j w sigma E' D P a + sigma E' D E v    =  j w sigma E' D P A0
               with K the incremental (Newton) stiffness of the snapshot-0 solution (linearised iron, fixed stator
               position), P element-mean operator, D = diag(area), E magnet indicator; J from A0 + a.
    Loss = sum_h 1/2 sum_e |J_e|^2 / sigma area_e  x L x p (whole machine; peak phasors).

Finite length / axial segmentation (3-D end effect, applied per magnet as a factor on the 2-D loss)
    k_end(w, l) = 1 - (192 w / (pi^5 l)) sum_{n odd} tanh(n pi l / (2 w)) / n^5
    = loss of a w x l plate in a uniform field derivative relative to the infinitely long plate (the series of the
    torsion constant of a rectangle); w = magnet width in the cross-section, l = L / n_axial.  k_end -> 1 for l >> w,
    -> (pi l / 2 w)^2 / 3 for l << w.
Segmentation across the width in the cross-section: n_width pieces per magnet (separate zero-current groups).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def k_end(w, l, nmax=199):
    n = np.arange(1, nmax + 1, 2)[:, None]
    w, l = np.atleast_1d(np.asarray(w, float)), np.atleast_1d(np.asarray(l, float))
    return 1 - 192 * w / (np.pi ** 5 * l) * np.sum(np.tanh(n * np.pi * l / (2 * w)) / n ** 5, axis=0)


class MagnetLoss:
    def __init__(self, mach, n_width=1):
        fe, g = mach.fe, mach.geo
        self.mach, self.fe = mach, fe
        rt = g.rotor
        Tst = len(g.stator.tris)
        sel = np.flatnonzero(rt.mat == 2)
        self.el = sel                                   # rotor element index
        self.area = rt.area[sel]
        mid = rt.magnet_id[sel]
        cen = rt.nodes[rt.tris[sel]].mean(1)
        # magnet width (long side in the cross-section) from the principal axis of each magnet
        groups, width = np.empty(len(sel), int), []
        ng = 0
        for m in np.unique(mid):
            k = np.flatnonzero(mid == m)
            P = rt.nodes[rt.tris[sel[k]]].reshape(-1, 2)
            c0 = P.mean(0)
            u = np.linalg.svd(P - c0, full_matrices=False)[2][0]
            s_n = (rt.nodes[rt.tris[sel[k]]] - c0) @ u                # node projections (n, 3)
            w = s_n.max() - s_n.min()
            s = (cen[k] - c0) @ u
            piece = np.clip(((s - s_n.min()) / w * n_width).astype(int), 0, n_width - 1)
            groups[k] = ng + piece
            ng += n_width
            width += [w / n_width] * n_width
        self.group, self.width, self.ng = groups, np.array(width), ng
        self.magnet_of_group = np.repeat(np.unique(mid), n_width)
        # P: element mean of A (Nm x ndof) - nodal values via the rotor dofs
        d = fe.dof[fe.tri_r[sel]]
        rows = np.repeat(np.arange(len(sel)), 3)
        ok = d.ravel() >= 0
        self.P = sp.csr_matrix((np.full(ok.sum(), 1 / 3), (rows[ok], d.ravel()[ok])), shape=(len(sel), fe.ndof))
        self.E = sp.csr_matrix((np.ones(len(sel)), (np.arange(len(sel)), groups)), shape=(len(sel), ng))
        self.D = sp.diags(self.area)

    def harmonics(self, sols):
        """element-mean A of the magnets over T/6 -> complex peak phasors per rotor-frame harmonic m (h = 6 m)"""
        A0 = np.array([self.P @ s["A"] for s in sols])                # (n6, Nm)
        n6 = len(sols)
        F = np.fft.rfft(A0, axis=0) / n6 * 2
        if n6 % 2 == 0:
            F[-1] /= 2
        return F[1:]                                                  # m = 1 .. n6/2

    def loss(self, sols, f_e, sigma, mode="rl", n_axial=1, ref=0):
        """W per group (whole machine) and totals; f_e [Hz], sigma [S/m]."""
        fe, g = self.fe, self.mach.geo
        Ah = self.harmonics(sols)
        L, p = g.L, g.p
        if mode == "reaction":
            s0 = sols[ref]
            Kinc = fe._jacobian(s0["A"], s0["nu"], s0["dnu"]).tocsc()
            PtDP = (self.P.T @ self.D @ self.P).tocsc()
            PtDE = (self.P.T @ self.D @ self.E).tocsc()
            EtDE = (self.E.T @ self.D @ self.E).tocsc()
        Pg = np.zeros((Ah.shape[0], self.ng))
        for m, a0 in enumerate(Ah, start=1):
            w = 2 * np.pi * 6 * m * f_e
            if mode == "rl":
                J = -1j * w * sigma * (a0 - self.E @ ((self.E.T @ (self.area * a0)) / (self.E.T @ self.area)))
            else:
                M = sp.bmat([[Kinc + 1j * w * sigma * PtDP, -sigma * PtDE],
                             [-1j * w * sigma * PtDE.T, sigma * EtDE]], format="csc")
                rhs = np.r_[-1j * w * sigma * (self.P.T @ (self.area * a0)),
                            1j * w * sigma * (self.E.T @ (self.area * a0))]
                x = splu(M).solve(rhs)
                a, v = x[:fe.ndof], x[fe.ndof:]
                J = -1j * w * sigma * (a0 + self.P @ a) + sigma * (self.E @ v)
            Pg[m - 1] = 0.5 * (self.E.T @ (np.abs(J) ** 2 / sigma * self.area)) * L * p
        ke = k_end(self.width, L / n_axial)
        tot2d = Pg.sum(0)
        return dict(P2d=float(tot2d.sum()), P=float((tot2d * ke).sum()), per_harmonic=(Pg * ke).sum(1),
                    per_group=tot2d * ke, k_end=ke, width_mm=self.width * 1e3, h=6 * np.arange(1, Pg.shape[0] + 1))
