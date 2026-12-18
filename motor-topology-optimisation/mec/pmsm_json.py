# -*- coding: utf-8 -*-
"""
Polar MBGRN (partial cells) of an interior-PM machine read from a pyleecan machine JSON (MachineIPMSM: LamHole rotor
with HoleUD holes, LamSlotWind stator with SlotW21 / SlotW11 slots, double-layer radial winding). Generalisation of
mec/ref_pmsm.py (which stays as the validated LCA_REE_PMSM model); same conventions:

- one pole (pi/p mech, anti-periodic), x = theta, y = r; the left-handed solver frame (J enters as -J, A = -A_solver);
- rotor turned by whole cells, 6 positions over 60 deg el (nth multiple of 18: 10 deg el steps); psi_d, psi_q as means,
  T_dq = 3/2 p (psi_d Iq - psi_q Id);
- d axis from the open-circuit flux-linkage space vector (calibrate), so no pyleecan angle convention is needed;
- magnet magnetisation = d axis of the hole (+x in the JSON) + magnetization_dict_offset (pyleecan HoleUD), checked to
  be the normal of the magnet's first edge;
- stator iron B-H with the stacking factor Kf1 of the stator (B = Kf B_steel + (1 - Kf) mu0 H), rotor Kf = 1, as the
  in-house FE (opt/evaluate.py) that was validated against FEMM.

python -m mec.pmsm_json data/machines/ODYSSEV_Gmix_N33_11t8p_L116_NO25.json --oc
python -m mec.pmsm_json <json> --map --out <csv> [--Iq 5,80,...] [--Id -400,...] [--nth 288 --hr 0.25 --hs 0.3 --sub 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from os.path import dirname, abspath

import numpy as np
import scipy.sparse as sp
from matplotlib.path import Path

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

from mec.homog import HomProblem, HomMBGRN          # noqa: E402


def _c(s):
    return complex(str(s).replace(" ", ""))


def _ring(line_list, n_arc=13):
    pts = []
    for ln in line_list:
        b = _c(ln["begin"])
        if ln["__class__"].startswith("Arc"):
            if "center" in ln and "angle" in ln:
                c, ang = _c(ln["center"]), float(ln["angle"])
            else:                                     # Arc1: begin, end, radius (sign = side)
                e, R = _c(ln["end"]), float(ln["radius"])
                m, h = (b + e) / 2, abs(e - b) / 2
                d = np.sqrt(max(R * R - h * h, 0.0)) * 1j * (e - b) / abs(e - b)
                c = m + (d if R > 0 else -d)
                ang = np.angle((e - c) / (b - c))
            for t in np.linspace(0, ang, n_arc)[:-1]:
                pts.append(c + (b - c) * np.exp(1j * t))
        else:
            pts.append(b)
    return np.array(pts)


@dataclass
class HomProblem2(HomProblem):
    """HomProblem with a second iron curve (stator) on the cells where st is True"""
    iron_st: object = None
    st: np.ndarray = None

    def nu_xy(self, bx, by, want_df=False):
        self._mask = self.st.ravel()[self.f.ravel() > 1e-3] if self.st is not None else None
        return super().nu_xy(bx, by, want_df)

    def _iron(self, b2):
        if self.iron_st is None or self._mask is None:
            return super()._iron(b2)
        nu, dnu = self.iron.nu(b2), self.iron.dnu_db2(b2)
        m = self._mask
        if m.any():
            nu[m], dnu[m] = self.iron_st.nu(b2[m]), self.iron_st.dnu_db2(b2[m])
        return nu, dnu


class JsonPMSM:
    def __init__(self, path, nth=288, hr=0.25e-3, hs=0.3e-3, sub=4, h_deep=1e-3, h_yoke=1e-3, n_gap=3, T_mag=None,
                 holes=None, tooth=None):
        """holes: optional [(kind, complex polygon [m], magnetisation angle [rad] or None)] in the pole frame (d axis on
        +x) replacing the JSON rotor holes (magnet grade still from the JSON); tooth: optional (w_t, d_s) [m]: parallel
        teeth of width w_t, slot bottom moved out by d_s (opt.geom.stator_variant), opening / wedge of the JSON slot"""
        from opt.materials import BHCurve
        M = json.load(open(path))
        self.name = M["name"]
        R, S = M["rotor"], M["stator"]
        W = S["winding"]
        self.p = int(W["p"])
        self.tau = np.pi / self.p
        self.Zs = int(S["slot"]["Zs"])
        self.spp = self.Zs // (2 * self.p)                       # slots per pole
        if self.Zs % (2 * self.p):
            raise ValueError("slots per pole must be an integer (one-pole anti-periodic model)")
        self.npcp = int(W["Npcp"])
        self.la = float(S["L1"])
        self.R_ri, self.R_ro = float(R["Rint"]), float(R["Rext"])
        self.R_si, self.R_so = float(S["Rint"]), float(S["Rext"])
        self.slot = S["slot"]
        self.tooth = tooth
        wm = np.array(W["wind_mat"], float)                      # [Nrad, Ntan, Zs, qs]
        if wm.shape[1] != 1:
            raise ValueError("only radial layers (Ntan = 1) are implemented")
        self.nlay = wm.shape[0]
        self.wind = wm[:, 0, :self.spp, :]                       # [layer, slot in the pole, phase]
        # anti-periodicity of the winding over one pole
        if not np.allclose(wm[:, 0, self.spp:2 * self.spp, :], -self.wind):
            raise ValueError("winding is not anti-periodic over one pole")
        # magnets
        self.holes = []
        mag = None
        for h in R["hole"]:
            off = h.get("magnetization_dict_offset") or {}
            k = 0
            for s in h["surf_list"]:
                poly = _ring(s["line_list"])
                if s["label"].startswith("HoleMag"):
                    m = h["magnet_dict"][f"magnet_{k}"]
                    mag = m["mat_type"]["mag"]
                    self.holes.append(("magnet", poly, float(off.get(f"magnet_{k}", 0.0))))
                    k += 1
                else:
                    self.holes.append(("void", poly, None))
            if float(h.get("Alpha0", 0)) != 0:
                raise ValueError("Alpha0 != 0 not implemented")
        self.Br = float(mag["Brm20"]) if T_mag is None else float(mag["Brm20"]) * (1 + float(mag["alpha_Br"]) * (T_mag - 20))
        self.mur_pm = float(mag["mur_lin"])
        if holes is not None:
            self.holes = list(holes)
        r_mag = min(abs(z) for _, poly, _ in self.holes for z in poly)
        bh_r = np.array(R["mat_type"]["mag"]["BH_curve"]["value"])
        bh_s = np.array(S["mat_type"]["mag"]["BH_curve"]["value"])
        self.iron_r = BHCurve(bh_r[:, 0], bh_r[:, 1], Kf=1.0, name=R["mat_type"]["name"])
        self.iron_s = BHCurve(bh_s[:, 0], bh_s[:, 1], Kf=float(S.get("Kf1") or 1.0), name=S["mat_type"]["name"])
        # radial grid: coarse below the magnets, fine hr over the magnet / bridge zone, n_gap cells in the gap, fine hs
        # over the slots, coarse yoke
        seg = lambda a, b, h: np.linspace(a, b, max(int(round((b - a) / h)), 1) + 1)
        r_fine = r_mag - 2e-3
        self.h_slot = self._slot_depth()
        r_sl = self.R_si + self.h_slot + 1e-3
        self.re = np.r_[np.geomspace(0.4 * self.R_ri, self.R_ri, 5)[:-1], seg(self.R_ri, r_fine, h_deep)[:-1],
                        seg(r_fine, self.R_ro, hr)[:-1], np.linspace(self.R_ro, self.R_si, n_gap + 1)[:-1],
                        seg(self.R_si, r_sl, hs)[:-1], seg(r_sl, self.R_so, h_yoke)]
        if nth % 18:
            raise ValueError("nth must be a multiple of 18 (10 deg el steps)")
        self.nth, self.sub = nth, sub
        self.dth = self.tau / nth
        self._build()
        self.theta_A, self.seq, self._Phi = None, 1, None

    # ------------------------------------------------------------------ geometry
    def _slot_depth(self):
        s = self.slot
        if s["__class__"] in ("SlotW21", "SlotW11"):
            return float(s["H0"]) + float(s["H1"]) + float(s["H2"]) + (self.tooth[1] if self.tooth else 0.0)
        raise ValueError(f"slot {s['__class__']} not implemented")

    def slot_polygons(self, n_arc=16):
        """local coordinates (x radial from the centre, y tangential): opening + wedge (air), winding body, layer bounds"""
        s = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in self.slot.items()}
        W0, H0, H1, W1, W2, H2 = s["W0"], s["H0"], s["H1"], s["W1"], s["W2"], s["H2"]
        x0 = self.R_si - 1e-4
        x1 = self.R_si + H0
        x2 = x1 + H1
        air = np.array([[x0, -W0 / 2], [x1, -W0 / 2], [x2, -W1 / 2], [x2, W1 / 2], [x1, W0 / 2], [x0, W0 / 2]])
        if self.tooth is not None:                         # parallel teeth: half slot width x tan(pi/Zs) - w_t / (2 cos)
            w_t, d_s = self.tooth
            H2 = H2 + d_s
            th = np.pi / self.Zs
            y = lambda x: x * np.tan(th) - w_t / (2 * np.cos(th))
            body = np.array([[x2, -y(x2)], [x2 + H2, -y(x2 + H2)], [x2 + H2, y(x2 + H2)], [x2, y(x2)]])
        elif s["__class__"] == "SlotW21":
            body = np.array([[x2, -W1 / 2], [x2 + H2, -W2 / 2], [x2 + H2, W2 / 2], [x2, W1 / 2]])
        else:                                                 # SlotW11: round bottom R1
            R1 = s["R1"]
            xc = x2 + H2 - R1
            t = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
            body = np.r_[[[x2, -W1 / 2], [xc, -W2 / 2]], np.c_[xc + R1 * np.cos(t), R1 * np.sin(t)], [[xc, W2 / 2], [x2, W1 / 2]]]
        bounds = x2 + H2 * np.arange(self.nlay + 1) / self.nlay    # layer 0 next to the air gap
        return air, body, bounds

    def classify(self, TH, RS):
        shp = TH.shape
        xy = np.c_[(RS * np.cos(TH)).ravel(), (RS * np.sin(TH)).ravel()]
        code = np.zeros(shp, int)
        br_r, br_t = np.zeros(shp), np.zeros(shp)
        lay = np.full(shp, -1)
        rot = (RS >= self.R_ri) & (RS < self.R_ro)
        code[rot] = 1
        e = np.exp(1j * self.tau / 2)
        for kind, poly, off in self.holes:
            z = poly * e
            inside = Path(np.c_[z.real, z.imag]).contains_points(xy).reshape(shp) & rot
            if kind == "magnet":
                code[inside] = 2
                alpha = self.tau / 2 + off
                br_r[inside] = self.Br * np.cos(alpha - TH[inside])
                br_t[inside] = self.Br * np.sin(alpha - TH[inside])
            else:
                code[inside] = 0
        st = RS >= self.R_si
        code[st] = 1
        air, body, bounds = self.slot_polygons()
        for z in range(self.spp):
            ang = (z + 0.5) * 2 * np.pi / self.Zs
            c, s = np.cos(-ang), np.sin(-ang)
            loc = np.c_[c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]]
            op = Path(air).contains_points(loc).reshape(shp) & st
            bd = Path(body).contains_points(loc).reshape(shp) & st
            code[op | bd] = 0
            lx = loc[:, 0].reshape(shp)
            for l in range(self.nlay):
                lay[bd & (lx >= bounds[l]) & (lx < bounds[l + 1] + (1 if l == self.nlay - 1 else 0))] = l * self.spp + z
        return code, br_r, br_t, lay

    def _build(self):
        nth, k = self.nth, self.sub
        nr = len(self.re) - 1
        u = (np.arange(k) + 0.5) / k
        th = (np.arange(nth)[:, None] + u[None, :]).ravel() * self.dth
        lr = np.log(self.re)
        rs = np.exp((lr[:-1, None] + u[None, :] * np.diff(lr)[:, None]).ravel())
        TH, RS = np.meshgrid(th, rs)
        code, br_r, br_t, lay = self.classify(TH, RS)
        blk = lambda Z: Z.reshape(nr, k, nth, k)
        isfe = blk(code == 1).mean(axis=(1, 3))
        ism = blk(code == 2).mean(axis=(1, 3))
        self.f0 = isfe
        self.Br_r0, self.Br_t0 = blk(br_r).mean(axis=(1, 3)), blk(br_t).mean(axis=(1, 3))
        nonfe = 1 - isfe
        self.mu_n0 = np.where(nonfe > 0, (ism * self.mur_pm + (nonfe - ism)) / np.maximum(nonfe, 1e-12), 1.0)
        rc = np.sqrt(self.re[:-1] * self.re[1:])
        ox = (u - 0.5)[None, None, None, :] * (rc * self.dth)[:, None, None, None]
        oy = (u - 0.5)[None, :, None, None] * np.diff(self.re)[:, None, None, None]
        chi = blk(code == 1).astype(float) - isfe[:, None, :, None]
        gx, gy = (chi * ox).mean(axis=(1, 3)), (chi * oy).mean(axis=(1, 3))
        nrm = np.hypot(gx, gy)
        ok = nrm > 1e-15
        self.nx0 = np.where(ok, gx / np.where(ok, nrm, 1), 1.0)
        self.ny0 = np.where(ok, gy / np.where(ok, nrm, 1), 0.0)
        self.wl = np.array([[blk(lay == l * self.spp + z).mean(axis=(1, 3)) for z in range(self.spp)]
                            for l in range(self.nlay)])
        self.rotor_rows = np.where(self.re[1:] <= self.R_ro + 1e-12)[0]
        rcell = np.repeat(rc[:, None], nth, axis=1)
        self.st_cells = rcell > self.R_si

    # ------------------------------------------------------------------ problem
    def problem(self, shift, J_layers, f_rotor=None):
        f, Br_r, Br_t = self.f0.copy(), self.Br_r0.copy(), self.Br_t0.copy()
        nx_, ny_, mun = self.nx0.copy(), self.ny0.copy(), self.mu_n0.copy()
        rr = self.rotor_rows
        if f_rotor is not None:
            f[rr] = f_rotor
        for A in (f, Br_r, Br_t, nx_, ny_, mun):
            A[rr] = np.roll(A[rr], shift, axis=1)
        if shift:
            Br_r[rr, :shift] *= -1
            Br_t[rr, :shift] *= -1
        Jz = -np.einsum("lz,lzij->ij", J_layers, self.wl)
        mat = np.where(f == 1, 1, 0)
        return HomProblem2(np.full(self.nth, self.dth), np.diff(self.re), mat, Br_t, Br_r, Jz, la=self.la,
                           mur_pm=self.mur_pm, iron=self.iron_r, anti=True, r_edges=self.re,
                           f=f, nx_=nx_, ny_=ny_, mu_n=mun, iron_st=self.iron_s, st=self.st_cells)

    def cell_area(self):
        r1, r2 = self.re[:-1], self.re[1:]
        return np.repeat(((r2 ** 2 - r1 ** 2) * self.dth / 2)[:, None], self.nth, axis=1)

    def layer_area(self):
        ar = self.cell_area()
        return ar, np.einsum("lzij,ij->lz", self.wl, ar)

    def flux_operator(self, model):
        if self._Phi is None:
            V = model.V
            nr, nth = len(self.re) - 1, self.nth
            I, Jc = np.meshgrid(np.arange(nr), np.arange(nth), indexing="ij")
            I, Jc = I.ravel(), Jc.ravel()
            Cav = V.op(np.arange(nr * nth), [(I, Jc, 0.25), (I + 1, Jc, 0.25), (I, Jc + 1, 0.25), (I + 1, Jc + 1, 0.25)], nr * nth)
            ar, la_ = self.layer_area()
            Wt = np.einsum("lzij,ij,lz,lzp->pij", self.wl, ar, 1 / la_, self.wind).reshape(3, -1)
            self._Phi = -(2 * self.p / self.npcp * self.la) * sp.csr_matrix(Wt) @ Cav
        return self._Phi

    def layer_J(self, i_abc):
        _, la_ = self.layer_area()
        return np.einsum("lzp,p->lz", self.wind, i_abc) / self.npcp / la_

    def theta_e(self, shift):
        return self.seq * self.p * (self.tau / 2 + shift * self.dth) - self.theta_A

    def calibrate(self, verbose=True):
        step = self.nth // 18
        out = []
        for k in range(6):
            m = HomMBGRN(self.problem(k * step, np.zeros((self.nlay, self.spp))))
            s = m.solve()
            out.append(self.flux_operator(m) @ s["a"])
        out = np.array(out)
        al = 2 / 3 * (out[:, 0] - out[:, 1] / 2 - out[:, 2] / 2)
        be = (out[:, 1] - out[:, 2]) / np.sqrt(3)
        ang = np.unwrap(np.angle(al + 1j * be))
        th_d = self.p * (self.tau / 2 + np.arange(6) * step * self.dth)
        self.seq = 1 if ang[-1] > ang[0] else -1
        self.theta_A = float(np.angle(np.mean(np.exp(1j * (self.seq * th_d - ang)))))
        psi_m = np.abs(al + 1j * be).mean()
        if verbose:
            print(f"  calibration: sequence {self.seq:+d}, theta_A {np.degrees(self.theta_A):.2f} deg el, "
                  f"psi_m {psi_m * 1e3:.2f} mWb", flush=True)
        return psi_m

    def _park_rows(self, te):
        q = 2 * np.pi / 3
        c = 2 / 3 * np.array([np.cos(te), np.cos(te - q), np.cos(te + q)])
        s = -2 / 3 * np.array([np.sin(te), np.sin(te - q), np.sin(te + q)])
        if self.seq < 0:
            c, s = c[[0, 2, 1]], s[[0, 2, 1]]
        return np.vstack([c, s])

    def shifts(self, npos=None):
        """rotor shifts [cells]: default 6 x 10 deg el over 60 deg el; npos: npos positions spread over one slot pitch"""
        if npos is None:
            return [k * (self.nth // 18) for k in range(6)]
        sp = self.nth / self.spp                            # cells per slot pitch
        return [int(round(k * sp / npos)) for k in range(npos)]

    def point(self, Id, Iq, a0=None, f_rotor=None, grad=False, npos=None):
        res, a, G = [], a0, []
        t0, it = time.time(), 0
        rr = self.rotor_rows
        for sh in self.shifts(npos):
            te = self.theta_e(sh)
            i_abc = np.array([Id * np.cos(te - q) - Iq * np.sin(te - q) for q in (0, 2 * np.pi / 3, -2 * np.pi / 3)])
            if self.seq < 0:
                i_abc = i_abc[[0, 2, 1]]
            P = self.problem(sh, self.layer_J(i_abc), f_rotor)
            m = HomMBGRN(P)
            s = m.solve(a0=a)
            it += s["it"]
            a = s["a"]
            Pk = np.asarray((self.flux_operator(m).T @ self._park_rows(te).T).T)
            pd, pq = Pk @ a
            res.append((pd, pq))
            if grad:
                gd, gq = m.grad_f(a, [Pk[0], Pk[1]])
                back = lambda g: np.roll(g.reshape(P.ny, P.nx)[rr], -sh, axis=1)
                G.append((back(gd), back(gq)))
        pd, pq = np.mean(res, axis=0)
        out = dict(Id=Id, Iq=Iq, psi_d=pd, psi_q=pq, T_dq=1.5 * self.p * (pd * Iq - pq * Id),
                   t=time.time() - t0, newton=it, n=m.V.n)
        if grad:
            gd, gq = np.mean([g[0] for g in G], axis=0), np.mean([g[1] for g in G], axis=0)
            out.update(g_psi_d=gd, g_psi_q=gq, g_T=1.5 * self.p * (gd * Iq - gq * Id))
        return out, a

    def plot_geometry(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        TH, RR = np.meshgrid(np.r_[0, np.cumsum(np.full(self.nth, self.dth))], self.re)
        X, Y = RR * np.cos(TH), RR * np.sin(TH)
        fig, ax = plt.subplots(figsize=(9, 9))
        Z = self.f0 + 2 * (np.sqrt(self.Br_r0 ** 2 + self.Br_t0 ** 2) > 0) + 3 * (self.wl.sum(axis=(0, 1)) > 0)
        ax.pcolormesh(X * 1e3, Y * 1e3, Z, cmap="viridis", shading="flat")
        ax.set_aspect("equal"); ax.set_title(f"{self.name}: iron fraction / magnets / winding, one pole")
        r0 = self.R_ri * 0.9 * 1e3
        ax.set_xlim(r0 * np.cos(self.tau), self.R_so * 1e3); ax.set_ylim(0, self.R_so * np.sin(self.tau) * 1e3)
        fig.savefig(path, dpi=140)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--nth", type=int, default=288)
    ap.add_argument("--hr", type=float, default=0.25)
    ap.add_argument("--hs", type=float, default=0.3)
    ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--oc", action="store_true", help="open circuit only")
    ap.add_argument("--geo", default=None, help="write a geometry check PNG")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--Id", default="-400,-320,-240,-160,-80,-5,0")
    ap.add_argument("--Iq", default="5,80,160,240,320,400")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    M = JsonPMSM(a.json, a.nth, a.hr * 1e-3, a.hs * 1e-3, a.sub)
    print(f"{M.name}: {M.Zs} slots, {2 * M.p} poles, grid {M.nth} x {len(M.re) - 1}, "
          f"{(len(M.re) - 2) * M.nth} unknowns, Br {M.Br:.4f} T", flush=True)
    if a.geo:
        M.plot_geometry(a.geo)
    psi_m = M.calibrate()
    print(f"  open circuit {time.time() - t0:.0f} s", flush=True)
    if not a.map:
        return
    import pandas as pd
    rows, a0 = [], None
    for iq in [float(x) for x in a.Iq.split(",")]:
        for idd in [float(x) for x in a.Id.split(",")]:
            r, a0 = M.point(idd, iq, a0)
            r["psi_m_calib"] = psi_m
            rows.append(r)
            print(f"Id {idd:6.0f} Iq {iq:5.0f}: psi_d {r['psi_d']*1e3:7.2f} psi_q {r['psi_q']*1e3:7.2f} mWb "
                  f"T {r['T_dq']:6.1f} Nm {r['t']:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(a.out or f"{M.name}_mbgrn.csv", index=False)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
