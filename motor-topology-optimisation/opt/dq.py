# -*- coding: utf-8 -*-
"""dq evaluation on the sector FE: currents from (Id, Iq) at a rotor position, Park of the phase flux linkages,
averaged over a few rotor positions within one slot-harmonic period. Amplitude-invariant Park, peak values."""
from __future__ import annotations

import numpy as np


class DQ:
    def __init__(self, fe, n_pos=4):
        self.fe, g = fe, fe.geo
        self.p = g.p
        self.th_ph = g.theta_U + np.array([0.0, 2, 4]) * np.pi / 3 * self._seq()
        self.n_pos = n_pos
        self.slot_el = 2 * np.pi * g.p / g.info["Zs"]

    def _seq(self):
        a = np.radians(self.fe.geo.info["phase_angles_deg"])
        d = (a[1] - a[0] + np.pi) % (2 * np.pi) - np.pi
        return np.sign(d) * 1.0       # +1: V axis at U + 120 deg el

    def positions(self, th_e0=0.0):
        """mechanical rotor positions so that the d-axis of pole 0 is at electrical angle th_e0 + k*slot/n"""
        g = self.fe.geo
        th_e = th_e0 + np.arange(self.n_pos) * self.slot_el / self.n_pos
        return th_e, th_e / self.p - g.d0

    def currents(self, th_e, Id, Iq):
        a = th_e - self.th_ph
        return Id * np.cos(a) - Iq * np.sin(a)

    def park(self, th_e, lam):
        a = th_e - self.th_ph
        return 2 / 3 * np.sum(lam * np.cos(a)), -2 / 3 * np.sum(lam * np.sin(a))

    def point(self, Id, Iq, A0s=None, scale=1.0, demag=False, demag_hk=None):
        fe = self.fe
        fe.pm_scale = scale
        th_e, phis = self.positions()
        out = []
        sols = []
        for k, (te, ph) in enumerate(zip(th_e, phis)):
            i = self.currents(te, Id, Iq)
            sol = fe.solve(ph, i, None, A0=None if A0s is None else A0s[min(k, len(A0s) - 1)])
            lam = fe.stator_flux_full(sol["A"])
            d, q = self.park(te, lam)
            T = fe.torque(sol)
            row = [d, q, T]
            if demag:
                H, ar = fe.magnet_H_par(sol)
                fr = float(ar[H < -demag_hk].sum() / ar.sum()) if demag_hk else 0.0
                row += [H.min(), fr]
            out.append(row)
            sols.append(sol["A"])
        out = np.array(out)
        r = dict(psi_d=out[:, 0].mean(), psi_q=out[:, 1].mean(), T=out[:, 2].mean(),
                 T_pp=out[:, 2].max() - out[:, 2].min())
        r["T_dq"] = 1.5 * self.p * (r["psi_d"] * Iq - r["psi_q"] * Id)
        if demag:
            r["Hmin"] = out[:, 3].min()
            r["frac_demag"] = out[:, 4].max()
        return r, sols
