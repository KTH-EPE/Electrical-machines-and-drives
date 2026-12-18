# -*- coding: utf-8 -*-
"""
Polar MBGRN of the LCA_REE_PMSM / Ref_PMSM machine (48 slots, 8 poles, single V) and comparison with the FEMM map
(femm_workflow, 36 positions per electrical period) - first test of the mesh-based reluctance network on an IPMSM.

Polar grid over one pole (45 deg mech, anti-periodic), annular-sector cells: the radial half-branch reluctance is
nu ln(r2/rc)/(dtheta la) and the tangential one nu (dtheta/2)/(la ln(r2/r1)) - the trapezoid formula of Diab et al.
The geometry is rasterised at the cell centres (no partial cells): rotor holes from data/machines/rotor_hole.json
(pyleecan HoleUD from the Maxwell DXF), stator SlotW11 (W0 2, H0 1, W1 4, W2 6, H2 20, R1 3 mm), two radial winding
layers split at mid height, wind_mat from Ref_PMSM_maxwell.json (layer 0 = next to the air gap).
Rotation: the rotor cells are shifted by whole cells (nth multiple of 18 -> 2.5 deg mech steps); 6 positions over
60 deg el (10 deg el steps, as FEMM's Nt 36) give psi_d, psi_q, T_dq as means. The d axis is calibrated on the
open-circuit flux linkages (psi_q = 0), so no pyleecan angle convention is needed.

The Cartesian solver is reused with x = theta, y = r. That frame is left-handed (e_theta x e_r = -z), so a physical
current density J enters as -J and the physical A_z is -A of the solver; B vectors map component-wise.

python -m mec.ref_pmsm --femm <femm_ref folder> [--nth 288 --hr 0.25 --hs 0.3] [--sub 4] [--points all|sub]
Partial cells (--sub k): k x k sub-samples per cell, laminate homogenisation (mec/homog.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np
import scipy.sparse as sp
from matplotlib.path import Path

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

from mec.mbgrn import Problem, MBGRN, PolarProblem          # noqa: E402

MACH = join(ROOT, "data", "machines")
P_POLE = 4
TAU = np.pi / 4                                 # one pole [rad mech]
R_SH, R_RI, R_RO, R_SI, R_SO = 0.010, 0.040, 0.06675, 0.0675, 0.100
LA = 0.127
SLOT = dict(W0=2e-3, H0=1e-3, W1=4e-3, W2=6e-3, H2=20e-3, R1=3e-3)
NPCP = 4


# ---------------------------------------------------------------------------- geometry
def _pts(c):
    return complex(c.replace(" ", ""))


def hole_polygons(path=join(MACH, "rotor_hole.json")):
    """[(kind, polygon xy [m] with the d axis on +x, magnetisation offset or None)]"""
    d = json.load(open(path))
    off = d["magnetization_dict_offset"]
    out, k_mag = [], 0
    for s in d["surf_list"]:
        pts = []
        for ln in s["line_list"]:
            b = _pts(ln["begin"])
            if ln["__class__"] == "Arc2":
                c, ang = _pts(ln["center"]), float(ln["angle"])
                for t in np.linspace(0, ang, 13)[:-1]:
                    pts.append(c + (b - c) * np.exp(1j * t))
            else:
                pts.append(b)
        xy = np.c_[np.real(pts), np.imag(pts)]
        if s["label"].startswith("HoleMag"):
            out.append(("magnet", xy, off[f"magnet_{k_mag}"]))
            k_mag += 1
        else:
            out.append(("void", xy, None))
    return out


def slot_polygons(n_arc=16):
    """SlotW11 in local coordinates (x radial from the machine centre, y tangential): opening, layer 0, layer 1"""
    W0, H0, W1, W2, H2, R1 = (SLOT[k] for k in ("W0", "H0", "W1", "W2", "H2", "R1"))
    x0 = R_SI - 1e-4
    xb = R_SI + H0                               # start of the slot body (H1 = 0)
    xc = xb + H2 - R1                            # centre of the round bottom
    opening = np.array([[x0, -W0 / 2], [xb, -W0 / 2], [xb, W0 / 2], [x0, W0 / 2]])
    t = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
    body = np.r_[[[xb, -W1 / 2], [xc, -W2 / 2]], np.c_[xc + R1 * np.cos(t), R1 * np.sin(t)], [[xc, W2 / 2], [xb, W1 / 2]]]
    xm = xb + (H2) / 2                           # layers split at mid height of the body
    return opening, body, xm


def radial_edges(hr, hs, n_shaft=6, n_gap=3, h_yoke=1e-3):
    seg = lambda a, b, h: np.linspace(a, b, max(int(round((b - a) / h)), 1) + 1)
    e = np.r_[np.geomspace(R_SH, R_RI, n_shaft + 1)[:-1], seg(R_RI, R_RO, hr)[:-1], np.linspace(R_RO, R_SI, n_gap + 1)[:-1],
              seg(R_SI, R_SI + 21e-3, hs)[:-1], seg(R_SI + 21e-3, R_SO, h_yoke)]
    return e


class RefPMSM:
    """sub = 1: material at the cell centre (binary cells); sub = k > 1: k x k sub-samples per cell -> iron fraction,
    interface normal, mean remanence, winding fraction (partial cells, mec/homog.py)"""

    def __init__(self, nth=288, hr=0.25e-3, hs=0.3e-3, iron=None, Br=1.1823733271755525, mur_pm=1.0428, sub=1):
        if nth % 18:
            raise ValueError("nth must be a multiple of 18 (2.5 deg mech steps)")
        self.nth, self.re, self.sub = nth, radial_edges(hr, hs), sub
        self.dth = TAU / nth
        self.Br, self.iron, self.mur_pm = Br, iron, mur_pm
        nr = len(self.re) - 1
        k = sub
        # sub-sample points: theta uniform inside the cell, r uniform in log (equal-area-ish for thin cells)
        u = (np.arange(k) + 0.5) / k
        th = (np.arange(nth)[:, None] + u[None, :]).ravel() * self.dth                     # [nth*k]
        lr = np.log(self.re)
        rs = np.exp((lr[:-1, None] + u[None, :] * np.diff(lr)[:, None]).ravel())          # [nr*k]
        TH, RS = np.meshgrid(th, rs)                                                     # [nr*k, nth*k]
        code, br_r, br_t, lay = self.classify(TH, RS)
        blk = lambda Z: Z.reshape(nr, k, nth, k)
        isfe = blk(code == 1).mean(axis=(1, 3))
        ism = blk(code == 2).mean(axis=(1, 3))
        self.f0 = isfe
        self.Br_r0, self.Br_t0 = blk(br_r).mean(axis=(1, 3)), blk(br_t).mean(axis=(1, 3))
        nonfe = 1 - isfe
        self.mu_n0 = np.where(nonfe > 0, (ism * mur_pm + (nonfe - ism)) / np.maximum(nonfe, 1e-12), 1.0)
        # interface normal in local (arc, r) lengths from the first moment of the iron indicator
        rc = np.sqrt(self.re[:-1] * self.re[1:])
        ox = (u - 0.5)[None, None, None, :] * (rc * self.dth)[:, None, None, None]
        oy = (u - 0.5)[None, :, None, None] * np.diff(self.re)[:, None, None, None]
        chi = blk(code == 1).astype(float) - isfe[:, None, :, None]
        gx, gy = (chi * ox).mean(axis=(1, 3)), (chi * oy).mean(axis=(1, 3))
        nrm = np.hypot(gx, gy)
        ok = nrm > 1e-15
        self.nx0 = np.where(ok, gx / np.where(ok, nrm, 1), 1.0)
        self.ny0 = np.where(ok, gy / np.where(ok, nrm, 1), 0.0)
        self.wl = np.array([[blk(lay == l * 6 + z).mean(axis=(1, 3)) for z in range(6)] for l in range(2)])   # [2,6,nr,nth]
        self.layers = self.wl > 0
        self.mat0 = np.where(isfe == 1, 1, np.where(ism == 1, 2, 0))
        self.rotor_rows = np.where(self.re[1:] <= R_RO + 1e-12)[0]
        W = json.load(open(join(MACH, "Ref_PMSM_maxwell.json")))["stator"]["winding"]["wind_mat"]
        self.wind = np.array(W)[:, 0, :6, :]                 # [layer, slot 0..5, phase]
        self.theta_A = None
        self.seq = 1
        self._Phi = None

    def classify(self, TH, RS):
        """points (theta, r) -> code (0 air, 1 iron, 2 magnet), Br_r, Br_theta, winding layer (l*6+z or -1)"""
        shp = TH.shape
        xy = np.c_[(RS * np.cos(TH)).ravel(), (RS * np.sin(TH)).ravel()]
        code = np.zeros(shp, int)
        br_r, br_t = np.zeros(shp), np.zeros(shp)
        lay = np.full(shp, -1)
        rot = (RS >= R_RI) & (RS < R_RO)
        code[rot] = 1
        e = np.exp(1j * TAU / 2)
        for kind, poly, off in hole_polygons():
            z = (poly[:, 0] + 1j * poly[:, 1]) * e
            inside = Path(np.c_[z.real, z.imag]).contains_points(xy).reshape(shp) & rot
            if kind == "magnet":
                code[inside] = 2
                alpha = TAU / 2 + off                        # magnetisation direction (pyleecan offset to the d axis)
                br_r[inside] = self.Br * np.cos(alpha - TH[inside])
                br_t[inside] = self.Br * np.sin(alpha - TH[inside])
            else:
                code[inside] = 0
        st = RS >= R_SI
        code[st] = 1
        opening, body, xm = slot_polygons()
        for z in range(6):
            ang = (z + 0.5) * 2 * np.pi / 48
            c, s = np.cos(-ang), np.sin(-ang)
            loc = np.c_[c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]]
            op = Path(opening).contains_points(loc).reshape(shp) & st
            bd = Path(body).contains_points(loc).reshape(shp) & st
            code[op | bd] = 0
            lx = loc[:, 0].reshape(shp)
            lay[bd & (lx < xm)] = z
            lay[bd & (lx >= xm)] = 6 + z
        return code, br_r, br_t, lay

    # --------------------------------------------------------------------- problem at a rotor shift
    def problem(self, shift, J_layers, f_rotor=None):
        """shift in cells (rotor turns by shift x dth); J_layers [2, 6] physical current density per layer;
        f_rotor: optional iron fraction of the rotor rows in the rotor frame (design field)"""
        from mec.homog import HomProblem
        f, Br_r, Br_t = self.f0.copy(), self.Br_r0.copy(), self.Br_t0.copy()
        nx_, ny_, mun = self.nx0.copy(), self.ny0.copy(), self.mu_n0.copy()
        rr = self.rotor_rows
        if f_rotor is not None:
            f[rr] = f_rotor
        for A in (f, Br_r, Br_t, nx_, ny_, mun):
            A[rr] = np.roll(A[rr], shift, axis=1)
        if shift:
            Br_r[rr, :shift] *= -1                       # cells that crossed the anti-periodic boundary
            Br_t[rr, :shift] *= -1
        Jz = -np.einsum("lz,lzij->ij", J_layers, self.wl)    # left-handed solver frame
        mat = np.where(f == 1, 1, 0)
        return HomProblem(np.full(self.nth, self.dth), np.diff(self.re), mat, Br_t, Br_r, Jz, la=LA,
                          mur_pm=self.mur_pm, iron=self.iron, anti=True, r_edges=self.re,
                          f=f, nx_=nx_, ny_=ny_, mu_n=mun)

    def cell_area(self):
        nr = len(self.re) - 1
        r1, r2 = self.re[:-1], self.re[1:]
        return np.repeat(((r2 ** 2 - r1 ** 2) * self.dth / 2)[:, None], self.nth, axis=1)

    def layer_area(self, P=None):
        ar = self.cell_area()
        return ar, np.einsum("lzij,ij->lz", self.wl, ar)

    def flux_operator(self, model):
        """Phi [3, n]: psi_abc = Phi @ a (whole machine, 8 poles, Npcp parallel paths); stator only -> shift-independent"""
        if self._Phi is None:
            V = model.V
            nr, nth = len(self.re) - 1, self.nth
            I, Jc = np.meshgrid(np.arange(nr), np.arange(nth), indexing="ij")
            I, Jc = I.ravel(), Jc.ravel()
            Cav = V.op(np.arange(nr * nth), [(I, Jc, 0.25), (I + 1, Jc, 0.25), (I, Jc + 1, 0.25), (I + 1, Jc + 1, 0.25)], nr * nth)
            ar, la_ = self.layer_area()
            Wt = np.einsum("lzij,ij,lz,lzp->pij", self.wl, ar, 1 / la_, self.wind).reshape(3, -1)
            self._Phi = -(2 * P_POLE / NPCP * LA) * sp.csr_matrix(Wt) @ Cav          # physical A = -A_solver
        return self._Phi

    def phase_flux(self, model, a):
        return self.flux_operator(model) @ a

    def layer_J(self, P, i_abc):
        _, la_ = self.layer_area()
        return np.einsum("lzp,p->lz", self.wind, i_abc) / NPCP / la_

    # --------------------------------------------------------------------- dq
    def theta_e(self, shift):
        return self.seq * P_POLE * (TAU / 2 + shift * self.dth) - self.theta_A

    def _model(self, P):
        from mec.homog import HomMBGRN
        return HomMBGRN(P)

    def calibrate(self, verbose=True):
        """open circuit at 6 positions: phase-A axis and phase sequence from the flux-linkage space vector"""
        step = self.nth // 18
        out = []
        for k in range(6):
            m = self._model(self.problem(k * step, np.zeros((2, 6))))
            s = m.solve()
            out.append(self.phase_flux(m, s["a"]))
        out = np.array(out)
        al = 2 / 3 * (out[:, 0] - out[:, 1] / 2 - out[:, 2] / 2)
        be = (out[:, 1] - out[:, 2]) / np.sqrt(3)
        ang = np.unwrap(np.angle(al + 1j * be))
        th_d = P_POLE * (TAU / 2 + np.arange(6) * step * self.dth)
        self.seq = 1 if ang[-1] > ang[0] else -1
        self.theta_A = float(np.angle(np.mean(np.exp(1j * (self.seq * th_d - ang)))))
        psi_m = np.abs(al + 1j * be).mean()
        if verbose:
            print(f"  calibration: sequence {self.seq:+d}, theta_A {np.degrees(self.theta_A):.2f} deg el, psi_m {psi_m * 1e3:.2f} mWb")
        return psi_m

    def _park_rows(self, te):
        """rows (d, q) such that [psi_d, psi_q] = rows @ psi_abc (amplitude invariant)"""
        q = 2 * np.pi / 3
        c = 2 / 3 * np.array([np.cos(te), np.cos(te - q), np.cos(te + q)])
        s = -2 / 3 * np.array([np.sin(te), np.sin(te - q), np.sin(te + q)])
        if self.seq < 0:
            c, s = c[[0, 2, 1]], s[[0, 2, 1]]
        return np.vstack([c, s])

    def point(self, Id, Iq, a0=None, f_rotor=None, grad=False):
        """mean psi_d, psi_q, T_dq over 6 positions; grad=True adds d(psi_d, psi_q, T_dq)/d f_rotor (rotor frame)"""
        step = self.nth // 18
        res, a = [], a0
        t0, it = time.time(), 0
        G = []
        rr = self.rotor_rows
        for k in range(6):
            sh = k * step
            te = self.theta_e(sh)
            i_abc = np.array([Id * np.cos(te - q) - Iq * np.sin(te - q) for q in (0, 2 * np.pi / 3, -2 * np.pi / 3)])
            if self.seq < 0:
                i_abc = i_abc[[0, 2, 1]]
            P = self.problem(sh, self.layer_J(None, i_abc), f_rotor)
            m = self._model(P)
            s = m.solve(a0=a)
            it += s["it"]
            a = s["a"]
            Pk = np.asarray((self.flux_operator(m).T @ self._park_rows(te).T).T)   # [2, n]: psi_d, psi_q
            pd, pq = Pk @ a
            res.append((pd, pq))
            if grad:
                gd, gq = m.grad_f(a, [Pk[0], Pk[1]])
                back = lambda g: np.roll(g.reshape(P.ny, P.nx)[rr], -sh, axis=1)
                G.append((back(gd), back(gq)))
        pd, pq = np.mean(res, axis=0)
        out = dict(Id=Id, Iq=Iq, psi_d=pd, psi_q=pq, T_dq=1.5 * P_POLE * (pd * Iq - pq * Id),
                   t=time.time() - t0, newton=it, n=m.V.n)
        if grad:
            gd, gq = np.mean([g[0] for g in G], axis=0), np.mean([g[1] for g in G], axis=0)
            out.update(g_psi_d=gd, g_psi_q=gq, g_T=1.5 * P_POLE * (gd * Iq - gq * Id))
        return out, a


def steel_no30():
    from opt.materials import BHCurve
    bh = np.array(json.load(open(join(MACH, "Ref_PMSM_maxwell.json")))["stator"]["mat_type"]["mag"]["BH_curve"]["value"])
    return BHCurve(bh[:, 0], bh[:, 1], Kf=1.0, name="NO30")


def load_femm(folder):
    import pandas as pd
    return pd.read_csv(join(folder, "FEMM_raw_points.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--femm", required=True, help="femm_ref folder (FEMM_raw_points.csv)")
    ap.add_argument("--nth", type=int, default=288)
    ap.add_argument("--hr", type=float, default=0.25, help="rotor radial cell [mm]")
    ap.add_argument("--hs", type=float, default=0.3, help="stator slot-region radial cell [mm]")
    ap.add_argument("--sub", type=int, default=1, help="sub-samples per cell side (1 = binary cells, >1 = partial cells)")
    ap.add_argument("--points", default="all", help="all | sub (corners + centre)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    F = load_femm(a.femm)
    M = RefPMSM(a.nth, a.hr * 1e-3, a.hs * 1e-3, iron=steel_no30(), sub=a.sub)
    print(f"grid: {M.nth} x {len(M.re) - 1} cells, unknowns {(len(M.re) - 2) * M.nth}")
    t0 = time.time()
    psi_m = M.calibrate()
    pts = F[["I_d", "I_q"]].to_numpy()
    if a.points == "sub":
        pts = pts[[0, 5, 30, 35, 14, 21]]
    rows, a0 = [], None
    for Id, Iq in pts:
        r, a0 = M.point(Id, Iq, a0)
        f = F[(F.I_d == Id) & (F.I_q == Iq)].iloc[0]
        r.update(psi_d_femm=f.Psi_d, psi_q_femm=f.Psi_q, T_femm=f["T"], T_dq_femm=f.T_dq)
        rows.append(r)
        print(f"  Id {Id:6.0f} Iq {Iq:5.0f}: psi_d {r['psi_d']*1e3:7.2f} ({f.Psi_d*1e3:7.2f}) mWb, psi_q {r['psi_q']*1e3:7.2f} "
              f"({f.Psi_q*1e3:7.2f}), T_dq {r['T_dq']:6.1f} ({f.T_dq:6.1f}) Nm, {r['t']:.1f} s", flush=True)
    import pandas as pd
    R = pd.DataFrame(rows)
    rng = lambda c: F[c].max() - F[c].min()
    summ = dict(nth=a.nth, hr_mm=a.hr, hs_mm=a.hs, sub=a.sub, unknowns=int(rows[0]["n"]), psi_m_mWb=psi_m * 1e3,
                t_total_s=time.time() - t0, t_per_solve_s=float(R.t.sum() / (6 * len(R))))
    for c, fc in (("psi_d", "Psi_d"), ("psi_q", "Psi_q"), ("T_dq", "T_dq")):
        e = (R[c] - R[c + "_femm" if c != "T_dq" else "T_dq_femm"]) / rng(fc) * 100
        summ[c] = dict(mean_abs_pct_of_range=float(e.abs().mean()), max_abs_pct_of_range=float(e.abs().max()))
    big = R.T_dq_femm > 50
    summ["T_dq_rel_pct_T>50Nm"] = dict(mean=float(((R.T_dq / R.T_dq_femm - 1)[big] * 100).mean()),
                                       max_abs=float(((R.T_dq / R.T_dq_femm - 1)[big] * 100).abs().max()))
    print(json.dumps(summ, indent=1))
    out = a.out or join(HERE, f"ref_pmsm_nth{a.nth}_hr{a.hr:g}_sub{a.sub}")
    R.to_csv(out + ".csv", index=False)
    json.dump(summ, open(out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
