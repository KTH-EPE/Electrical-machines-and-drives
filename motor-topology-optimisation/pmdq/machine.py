# -*- coding: utf-8 -*-
"""
PMMachine: the in-house sector FE of opt/ (fem.py, geom.py: one pole pair, periodic, sliding band, nonlinear
Newton) driven in the dq0 frame of EJ2201 Lecture 10 (transform.py).

Built straight from a JMAG geometry JSON (jmag/kth_design/<name>_geometry.json, written by export_design /
export_kth_geometry): real winding (Ntcoil, Npcp), stack length and magnets - no scaling from a reference winding.

Angles
    vartheta  electrical angle phase-a axis -> d axis (d = pole-0 magnet axis)
    th_e      electrical angle of the d axis in the mesh frame = vartheta + theta_U  (opt/dq.py, coreloss.py)
    phi_mech  rotor position of the FE = th_e / p - d0
"""
from __future__ import annotations

import json
import sys
from os.path import dirname, abspath

import numpy as np

ROOT = dirname(dirname(abspath(__file__)))          # IPMSM
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from opt.geom import build_sector, pockets_from_json      # noqa: E402
from opt.fem import SectorFE                              # noqa: E402
from opt.materials import BHCurve                         # noqa: E402
from .transform import T_abc_dq0, T_dq0_abc               # noqa: E402


class PMMachine:
    def __init__(self, geometry_json, h_rotor=1.2e-3, Nb=360, L_mm=None, Br=None, solver="superlu", verbose=False):
        G = json.load(open(geometry_json))
        self.G, self.name = G, G["machine"]["name"]
        pk = pockets_from_json(geometry_json)
        self.geo = geo = build_sector(G, pk, L=L_mm, Br=Br, Nb=Nb, h_rotor=h_rotor, verbose=verbose)
        bh = G["steel_BH"]
        st = BHCurve(np.array(bh["H_A_per_m"]), np.array(bh["B_T"]), Kf=G["machine"]["Kf_lam"])
        rt = BHCurve(np.array(bh["H_A_per_m"]), np.array(bh["B_T"]), Kf=1.0)
        self.fe = SectorFE(geo, st, rt, mur_pm=G["machine"]["magnet"]["mur"])
        self.fe.solver = solver
        self.p = geo.p
        a = np.radians(geo.info["phase_angles_deg"])
        d = (a[1] - a[0] + np.pi) % (2 * np.pi) - np.pi
        if not np.isclose(d, 2 * np.pi / 3, atol=1e-3):
            raise ValueError("phase V axis is not at U + 120 deg el (negative sequence winding): swap V and W")
        self.theta_U = geo.theta_U

    # ------------------------------------------------------------------ angles, currents, fluxes
    def phi_mech(self, vt):
        return (vt + self.theta_U) / self.p - self.geo.d0

    def solve(self, idq0, vt, A0=None, keep_jac=False):
        i_abc = T_dq0_abc(vt) @ np.r_[np.asarray(idq0, float), np.zeros(3 - len(idq0))]
        sol = self.fe.solve(self.phi_mech(vt), i_abc, None, A0=A0, keep_jac=keep_jac)
        sol["vt"] = vt
        return sol

    def flux_dq0(self, sol):
        """[psi_d, psi_q, psi_0] [Wb] of the whole machine"""
        return T_abc_dq0(sol["vt"]) @ self.fe.stator_flux_full(sol["A"])

    def torque(self, sol):
        return self.fe.torque(sol)

    def point(self, idq0, n_pos=4):
        """psi_dq0 and torque averaged over n_pos rotor positions within one slot pitch (as opt/dq.py)"""
        slot_el = 2 * np.pi * self.p / self.geo.info["Zs"]
        A, rows = None, []
        for k in range(n_pos):
            s = self.solve(idq0, k * slot_el / n_pos, A0=A)
            A = s["A"]
            rows.append(np.r_[self.flux_dq0(s), self.torque(s)])
        r = np.array(rows)
        return dict(psi_dq0=r[:, :3].mean(0), T=r[:, 3].mean(), T_pp=np.ptp(r[:, 3]))

    def sixth(self, idq0, n6=24):
        """solutions at th_e = k (pi/3) / n6, k = 0..n6-1 (one sixth of the electrical period; the stator wedge
        rotation and the T/6 periodicity of the rotor field give the full period, coreloss.py)"""
        out, A = [], None
        for k in range(n6):
            th_e = k * (np.pi / 3) / n6
            s = self.solve(idq0, th_e - self.theta_U, A0=A)
            A = s["A"]
            out.append(s)
        return out
