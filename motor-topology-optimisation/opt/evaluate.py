# -*- coding: utf-8 -*-
"""
Evaluation of one rotor cross-section of the KTH 1.2 kV IPMSM shape optimisation (stator, slots, 72 s / 8 p, fill fixed).

1. geometry    rotor_param.build + checks (no FE if violated)
2. stress      stress.rotor_stress at 24 360 rpm (1.2 x 20 300), unbonded magnets; calibrated to UCL:
               sigma_UCL = K_UCL sigma_FE, K_UCL = 336 MPa / sigma_FE(UCL-minimum layout); limit 336 / 1.1 = 305 MPa
3. EM, reference winding (Ntcoil 11, Npcp 8) and length L0 = 116 mm, magnets 70 C:
               psi_d, psi_q, T maps on an (Id, Iq) grid (rotor-position average), core-loss coefficients a, b, c
               (coreloss.py) on a coarse grid, demagnetisation at 150 C on the -Id axis and on MTPA.
4. sizing      L and the winding (Ntcoil / a) from the scaling laws of a fixed cross-section
                   psi = k_N k_L psi_ref(k_N I),  T = k_L T_ref(k_N I),  P_fe = k_L P_fe,ref(k_N I)
               (k_N = (Nt/a) / (11/8), k_L = L / L0; end effects neglected). The shortest L that meets every
               requirement is searched (bisection); IPOPT (casadi) for MTPA, the flux-weakening torque and the
               loss-minimising KPI point.
Requirements: 0-100 km/h <= 5.2 s with the motor mass and rotor inertia (vehicle_model.py), base speed within
+-5 % of 100 km/h (8 448 rpm, k_gear 10), J <= 12 A rms/mm2 at 100 kW at base speed, eta_KPI > 95 % at
10 753 rpm / 27.5 Nm with k_fe 1.7, I_lim <= 282.8 A pk, demagnetisation at 150 C (-Id at I_lim, MTPA at I_lim, steady
short circuit; demagnetised magnet area <= DEMAG_TOL), stress.
Objectives: stack length L [mm], magnet mass [kg] (both minimal at the shortest feasible L of a cross-section).
"""
from __future__ import annotations

import json
import os
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, join(ROOT, "src"))

from opt import rotor_param as rp            # noqa: E402
from opt.stress import rotor_stress          # noqa: E402

GEOM = join(ROOT, "jmag", "kth_design", "ODYSSEV_Gmix_N33_11t8p_L116_NO25_geometry.json")
STEEL = join(ROOT, "data", "materials", "NO25.json")

C = dict(
    Vdc=1200.0, u_mod=0.95, I_lim_max=282.8, n_base=8448.0, base_tol=0.05, t_acc=5.2, J_max=12.0,
    P_rated=100e3, n_kpi=10753.0, T_kpi=27.5, eta_kpi=0.95, k_fe=1.7, n_mech=24360.0,
    sigma_ucl=336e6, sigma_lim=336e6 / 1.1, sigma_fe_uclmin=740e6,       # FE value of the UCL-minimum layout (h 0.1 mm)
    T_perf=70.0, T_demag=150.0, alpha_Br=-0.0011, Hcj20=1600e3, beta_Hcj=-0.0055, k_sq=0.90, demag_tol=1e-3,
    Nt0=11, a0=8, L0=116.0, A_cu=7.534e-6,                                # copper per coil side [m2] (V0: 31.1 A/mm2 @ 241 A)
    R_act0=0.07216773 - 0.03888221, R_ew0=0.03888221,                     # 120 C, Nt 11 / a 8, L0 [Ohm]
    k_b=7.416743755781684e-04, m_fixed=16.9, m_active0=33.0, m_mag0=1.635, rho_m=7500.0, rho_fe=7600.0, Kf=0.95,
    J_shaft0=0.0033, L_shaft_extra=120.0,
    grid_I=630.0, n_grid=8, n_pos=3,
    core_Id=(-240.0, -120.0, 0.0), core_Iq=(15.0, 60.0, 120.0), n6=12,
    demag_I=(150.0, 300.0, 450.0, 600.0),
    L_min=40.0, L_max=122.0,                                              # stack at V0 level (116 mm + 5 %)
    fill=0.37, fill0=0.34, rho_cu=8960.0,                                  # slot fill (V0 reference values at 0.34)
    w_t0=4.257228, Acoil0=(20.48965 + 23.77443) / 2, r_coil0=(86.4384 + 92.5787) / 2,   # V0 slot (mm2, mm)
)


def U_max():
    return float(np.ceil(C["Vdc"] / np.sqrt(3) * C["u_mod"]))


# ============================================================================ cross-section (expensive)
def stator_props(w_t, d_s):
    """stator variant (geom.stator_variant) -> geometry dict, copper per coil side, resistance and mass terms"""
    from opt.geom import stator_variant, coil_areas
    G = stator_variant(GEOM, w_t, d_s)
    ca = coil_areas(G)
    A_coil = 0.5 * (ca[1][0] + ca[2][0])
    r_coil = 0.5 * (ca[1][1] + ca[2][1])
    k_A = C["Acoil0"] / A_coil * C["fill0"] / C["fill"]                  # copper area ratio V0 / this design
    Zs = G["machine"]["Zs"]
    dA_slot = 2 * (A_coil - C["Acoil0"]) * Zs * 1e-6                      # m2, whole machine
    dm_cu = 2 * Zs * C["Acoil0"] * 1e-6 * (C["fill"] - C["fill0"]) * C["rho_cu"]    # more copper in the V0 slot area
    return G, dict(w_t=w_t, d_s=d_s, yoke_mm=float(G["machine"]["stator_variant"]["yoke_mm"]),
                   A_coil_mm2=float(A_coil), A_cu=float(C["fill"] * A_coil * 1e-6),
                   R_act0=float(C["R_act0"] * k_A), R_ew0=float(C["R_ew0"] * k_A * r_coil / C["r_coil0"]),
                   dm_per_m=float(dA_slot * (C["fill"] * C["rho_cu"] - C["Kf"] * C["rho_fe"]) + dm_cu))


def section(x, out_dir=None, verbose=False, skip_em_if=1.15):
    """x: parameter dict for rotor_param, plus the stator variables w_t, d_s (default: V0 slots).
    Returns dict (JSON-serialisable) with everything the sizing needs."""
    t0 = time.time()
    x = dict(x)
    w_t, d_s = x.pop("w_t", C["w_t0"]), x.pop("d_s", 0.0)
    res = dict(x=dict(x, w_t=w_t, d_s=d_s), ok_geom=False)
    G, sp = stator_props(w_t, d_s)
    res["stator"] = sp
    g = rp.build(x)
    viol, meas = rp.checks(g)
    res["geom_viol"] = {k: float(v) for k, v in viol.items()}
    res["geom"] = {k: (float(v) if not isinstance(v, bool) else v) for k, v in meas.items()}
    res["magnet_area_mm2"] = float(rp.magnet_area(g))
    if max(viol.values()) > 0:
        return res
    res["ok_geom"] = True
    pk = rp.pockets(g)
    p = rp.DEFAULTS
    s = rotor_stress(pk, p["R_r"], p["R_i"], 4, C["n_mech"], h_pocket=0.1, return_mesh=True)
    sig = s["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"]
    res["sigma_ucl_MPa"] = sig / 1e6
    res["sigma_where_mm"] = [float(v) for v in s["where_mm"]]
    # rotor inertia per metre of stack (steel x Kf + magnets), from the stress mesh (steel) and the magnet polygons
    V, T = s["V"], s["T"]
    P = V[T]
    area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    r2 = (P[:, :, 0] ** 2 + P[:, :, 1] ** 2).mean(1)
    J_fe = 8 * C["rho_fe"] * C["Kf"] * np.sum(area * r2)
    J_m = 0.0
    for kind, poly, _ in pk:
        if kind == "magnet":
            z = poly * 1e-3
            a_ = 0.5 * abs(np.sum(z.real * np.roll(z.imag, -1) - np.roll(z.real, -1) * z.imag))
            J_m += 8 * C["rho_m"] * a_ * np.mean(np.abs(z) ** 2)          # rectangle: centroid r^2 + small term
    res["J_rotor_per_m"] = float(J_fe + J_m)
    res["m_rotor_fe_per_m"] = float(8 * C["rho_fe"] * C["Kf"] * area.sum())
    if sig > skip_em_if * C["sigma_lim"]:
        res["t_section"] = time.time() - t0
        return res
    res.update(em_maps(pk, G, verbose=verbose))
    res["t_section"] = time.time() - t0
    return res


def _fe(pk, G=None):
    from opt.geom import build_sector
    from opt.fem import SectorFE
    from opt.dq import DQ
    from opt.materials import BHCurve
    G = G if G is not None else json.load(open(GEOM))
    geo = build_sector(G, pk)
    bh = G["steel_BH"]
    st = BHCurve(np.array(bh["H_A_per_m"]), np.array(bh["B_T"]), Kf=G["machine"]["Kf_lam"])
    rt = BHCurve(np.array(bh["H_A_per_m"]), np.array(bh["B_T"]), Kf=1.0)
    fe = SectorFE(geo, st, rt, mur_pm=G["machine"]["magnet"]["mur"])
    return G, fe, DQ(fe, n_pos=C["n_pos"])


def em_maps(pk, G=None, verbose=False):
    from opt import coreloss as cl
    G, fe, dq = _fe(pk, G)
    steel = json.load(open(STEEL))["materials"]["NO25"]
    kh, kc, ke = float(steel["core_loss_kh"]), float(steel["core_loss_kc"]), float(steel["core_loss_ke"])
    out = {}
    # ---- dq maps, 70 C
    Id = np.linspace(-C["grid_I"], 0, C["n_grid"])
    Iq = np.linspace(0, C["grid_I"], C["n_grid"])
    PD, PQ, TT, TP = (np.zeros((len(Iq), len(Id))) for _ in range(4))
    A0 = None
    for i, iq in enumerate(Iq):
        for j, id_ in enumerate(Id[::-1]):            # from Id = 0 towards -I: warm start along the row
            jj = len(Id) - 1 - j
            r, A0 = dq.point(id_, iq, A0s=A0)
            PD[i, jj], PQ[i, jj], TT[i, jj], TP[i, jj] = r["psi_d"], r["psi_q"], r["T"], r["T_pp"]
        A0 = None
        if verbose:
            print(f"   map row Iq {iq:.0f}: psi_d {PD[i, -1]:.4f}  T(Id=0) {TT[i, -1]:.1f}", flush=True)
    out.update(Id=Id.tolist(), Iq=Iq.tolist(), psi_d=PD.tolist(), psi_q=PQ.tolist(), T=TT.tolist(), T_pp=TP.tolist())
    # ---- core-loss coefficients (raw), coarse grid
    CA = np.zeros((len(C["core_Iq"]), len(C["core_Id"]), 3))
    for i, iq in enumerate(C["core_Iq"]):
        for j, id_ in enumerate(C["core_Id"]):
            CA[i, j] = cl.coefficients(dq, id_, iq, kh, kc, ke, n6=C["n6"])
    out.update(core_Id=list(C["core_Id"]), core_Iq=list(C["core_Iq"]), core_abc=CA.tolist())
    # ---- demagnetisation, 150 C (Br scaled, linear magnet), worst rotor position of n_pos
    kBr = 1 + C["alpha_Br"] * (C["T_demag"] - C["T_perf"])
    Hk = C["k_sq"] * C["Hcj20"] * (1 + C["beta_Hcj"] * (C["T_demag"] - 20.0))
    out["Hk150"] = Hk
    dem = dict(I=list(C["demag_I"]), negId=[], mtpa=[], psi_d_negId=[])
    from scipy.interpolate import RectBivariateSpline
    sT = RectBivariateSpline(Iq, Id, TT)
    for I in C["demag_I"]:
        r, _ = dq.point(-I, 0.0, scale=kBr, demag=True, demag_hk=Hk)
        dem["negId"].append([Hk / max(-r["Hmin"], 1.0), r["frac_demag"]])
        dem["psi_d_negId"].append(r["psi_d"])
        gam = np.radians(np.linspace(90, 160, 71))
        tq = [float(sT(I * np.sin(gg), I * np.cos(gg))[0, 0]) for gg in gam]
        gm = gam[int(np.argmax(tq))]
        r, _ = dq.point(I * np.cos(gm), I * np.sin(gm), scale=kBr, demag=True, demag_hk=Hk)
        dem["mtpa"].append([Hk / max(-r["Hmin"], 1.0), r["frac_demag"]])
    r0, _ = dq.point(0.0, 0.0, scale=kBr)
    dem["psi_m150"] = r0["psi_d"]
    out["demag"] = dem
    fe.pm_scale = 1.0
    return out


# ============================================================================ sizing (cheap)
class Sizing:
    def __init__(self, sec):
        import casadi as ca
        self.ca = ca
        self.sec = sec
        self.st = sec.get("stator") or dict(A_cu=C["A_cu"], R_act0=C["R_act0"], R_ew0=C["R_ew0"], dm_per_m=0.0)
        Id, Iq = np.array(sec["Id"]), np.array(sec["Iq"])
        self.Iext = Iq[-1]
        flat = lambda Z: np.asarray(Z, float).ravel(order="C")
        self.f_pd = ca.interpolant("pd", "bspline", [Id, Iq], flat(sec["psi_d"]))
        self.f_pq = ca.interpolant("pq", "bspline", [Id, Iq], flat(sec["psi_q"]))
        self.f_T = ca.interpolant("T", "bspline", [Id, Iq], flat(sec["T"]))
        CA = np.array(sec["core_abc"])
        cid, ciq = np.array(sec["core_Id"]), np.array(sec["core_Iq"])
        self.f_core = [ca.interpolant(f"c{k}", "linear", [cid, ciq], flat(CA[:, :, k])) for k in range(3)]
        self.cid, self.ciq = cid, ciq
        self.mtpa = self._mtpa_curve()

    # ---------------- helpers on the reference maps
    def T_ref(self, i):
        return float(self.f_T(self.ca.DM(i))[0])

    def _mtpa_curve(self, n=40):
        ca = self.ca
        rows = []
        Tmax_grid = np.max(np.array(self.sec["T"]))
        for T in np.linspace(1.0, 0.98 * Tmax_grid, n):
            opti = ca.Opti()
            x = opti.variable(2)
            opti.minimize(x[0] ** 2 + x[1] ** 2)
            opti.subject_to(self.f_T(ca.vertcat(x[0], x[1])) == T)
            opti.subject_to(opti.bounded(-self.Iext, x[0], 0))
            opti.subject_to(opti.bounded(0, x[1], self.Iext))
            opti.set_initial(x, [-0.2 * self.Iext * T / Tmax_grid, 0.6 * self.Iext * T / Tmax_grid])
            opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 300})
            try:
                s = opti.solve()
                v = s.value(x)
                rows.append([T, v[0], v[1], np.hypot(*v), float(self.f_pd(v)[0]), float(self.f_pq(v)[0])])
            except RuntimeError:
                break
        return np.array(rows)          # T, id, iq, |i|, psi_d, psi_q

    def mtpa_at(self, T_ref):
        m = self.mtpa
        if T_ref > m[-1, 0] or len(m) < 3:
            return None
        return {k: float(np.interp(T_ref, m[:, 0], m[:, c])) for k, c in (("id", 1), ("iq", 2), ("i", 3), ("pd", 4), ("pq", 5))}

    def core_abc(self, id_, iq):
        x = [min(max(id_, self.cid[0]), self.cid[-1]), min(max(iq, self.ciq[0]), self.ciq[-1])]
        return [float(f(x)[0]) for f in self.f_core]

    # ---------------- vehicle
    @staticmethod
    def accel(T_max, n_b, veh, T_fw=None):
        import vehicle_model as vm
        n = np.array([0.0, n_b, max(n_b * 1.0001, 9000.0), 25000.0])
        if T_fw is not None:
            T = np.array([T_max, T_max, T_fw[1], T_fw[1] * T_fw[0] / 25000.0])
            n[2] = T_fw[0]
        else:
            T = np.array([T_max, T_max, T_max * n_b / n[2], T_max * n_b / 25000.0])
        env = vm.Envelope(n, T)
        return vm.accel_time(env, veh)[0]

    @staticmethod
    def vehicle(L, m_mag, J_rot_per_m, dm_per_m=0.0):
        import vehicle_model as vm
        kL = L / C["L0"]
        m_em = C["m_fixed"] + (C["m_active0"] - C["m_mag0"]) * kL + m_mag + dm_per_m * L * 1e-3
        J_em = J_rot_per_m * L * 1e-3 + C["J_shaft0"] * (L + C["L_shaft_extra"]) / (C["L0"] + C["L_shaft_extra"])
        return vm.vehicle(m_em=m_em, J_em=J_em), m_em, J_em

    def T_required(self, veh, n_b):
        lo, hi = 50.0, 600.0
        if self.accel(hi, n_b, veh) > C["t_acc"]:
            return np.inf
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if self.accel(mid, n_b, veh) <= C["t_acc"] - 0.02:     # margin: actual base speed differs slightly
                hi = mid
            else:
                lo = mid
        return hi

    # ---------------- electrical (actual machine, k_N, k_L)
    def base_speed(self, kN, kL, i_ref, pd, pq, R):
        """speed [rpm] where the MTPA point (reference current i_ref) reaches U_max"""
        I_d, I_q = i_ref[0] / kN, i_ref[1] / kN
        Pd, Pq = kN * kL * pd, kN * kL * pq
        # |(R Id - w Pq, R Iq + w Pd)| = U  ->  quadratic in w
        a = Pd ** 2 + Pq ** 2
        b = 2 * (R * I_q * Pd - R * I_d * Pq)
        c = R ** 2 * (I_d ** 2 + I_q ** 2) - U_max() ** 2
        disc = b * b - 4 * a * c
        if disc < 0:
            return 0.0
        w = (-b + np.sqrt(disc)) / (2 * a)
        return max(0.0, w / 4 * 60 / (2 * np.pi))

    def opt_point(self, n, kN, kL, R, I_lim, T=None, k_fe=None):
        """T None: max torque at speed n (I <= I_lim, U <= U_max); else: loss-minimising point for torque T"""
        ca = self.ca
        w = n * 2 * np.pi / 60 * 4
        U = U_max()
        opti = ca.Opti()
        x = opti.variable(2)                         # reference currents
        X = ca.vertcat(x[0], x[1])
        Id_, Iq_ = x[0] / kN, x[1] / kN
        Ud = R * Id_ - w * kN * kL * self.f_pq(X)
        Uq = R * Iq_ + w * kN * kL * self.f_pd(X)
        opti.subject_to(Ud ** 2 + Uq ** 2 <= U ** 2)
        opti.subject_to(Id_ ** 2 + Iq_ ** 2 <= I_lim ** 2)
        opti.subject_to(opti.bounded(-self.Iext, x[0], 0))
        opti.subject_to(opti.bounded(0, x[1], self.Iext))
        Tm = kL * self.f_T(X)
        f = n / 60 * 4
        if T is None:
            opti.minimize(-Tm)
            opti.set_initial(x, [-0.5 * I_lim * kN, 0.5 * I_lim * kN])
        else:
            P_cu = 1.5 * R * (Id_ ** 2 + Iq_ ** 2)
            P_fe = k_fe * kL * (self.f_core[0](X) * f + self.f_core[1](X) * f ** 2 + self.f_core[2](X) * f ** 1.5)
            opti.minimize(P_cu + P_fe)
            opti.subject_to(Tm == T)
            m = self.mtpa_at(T / kL)
            opti.set_initial(x, [m["id"], m["iq"]] if m else [-50.0, 50.0])
        opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 500})
        try:
            s = opti.solve()
        except RuntimeError:
            return None
        v = s.value(x)
        r = dict(id_ref=float(v[0]), iq_ref=float(v[1]), T=float(s.value(Tm)), I=float(np.hypot(*v) / kN))
        if T is not None:
            r["P_cu"] = float(s.value(P_cu))
            r["P_fe"] = float(s.value(P_fe))
        return r

    # ---------------- requirements at one L
    def at_length(self, L, detail=False):
        sec = self.sec
        kL = L / C["L0"]
        m_mag = 8 * sec["magnet_area_mm2"] * 1e-6 * L * 1e-3 * C["rho_m"]
        veh, m_em, J_em = self.vehicle(L, m_mag, sec["J_rotor_per_m"], self.st["dm_per_m"])
        out = dict(L=L, m_mag=m_mag, m_em=m_em, J_em=J_em)
        T_req = self.T_required(veh, C["n_base"])
        out["T_req"] = T_req
        m = self.mtpa_at(T_req / kL) if np.isfinite(T_req) else None
        viol = {}
        if m is None:
            viol["torque"] = 1.0 + (T_req / kL / self.mtpa[-1, 0] - 1 if np.isfinite(T_req) else 1.0)
            out["viol"] = viol
            return out
        # winding: k_N candidates, choose the one with the base speed closest to target (I_lim <= max)
        best = None
        for a in (1, 2, 4, 8):
            for Nt in range(1, 61):
                kN = (Nt / a) / (C["Nt0"] / C["a0"])
                R = kN ** 2 * (self.st["R_act0"] * kL + self.st["R_ew0"])
                I = m["i"] / kN
                n_b = self.base_speed(kN, kL, (m["id"], m["iq"]), m["pd"], m["pq"], R)
                dev = abs(n_b / C["n_base"] - 1)
                key = (I > C["I_lim_max"], dev, -a)
                if best is None or key < best[0]:
                    best = (key, dict(Nt=Nt, a=a, kN=kN, R=R, I_lim=I, n_b=n_b))
        w_ = best[1]
        out.update(w_)
        viol["I_lim"] = w_["I_lim"] / C["I_lim_max"] - 1
        viol["base"] = abs(w_["n_b"] / C["n_base"] - 1) - C["base_tol"]
        # acceleration with the actual base speed (flux weakening above it by IPOPT if n_b < 100 km/h)
        T_max = kL * self.T_ref([m["id"], m["iq"]])
        T_fw = None
        if w_["n_b"] < C["n_base"]:
            r = self.opt_point(C["n_base"] * 1.02, w_["kN"], kL, w_["R"], w_["I_lim"])
            T_fw = (C["n_base"] * 1.02, r["T"] if r else 0.0)
        t_acc = self.accel(T_max, w_["n_b"], veh, T_fw)
        out["t_acc"], out["T_max"] = t_acc, T_max
        viol["accel"] = t_acc / (C["t_acc"] + 0.005) - 1                     # time step 0.01 s
        # rated 100 kW at base speed: current density
        T_r = C["P_rated"] / (w_["n_b"] * 2 * np.pi / 60)
        mr = self.mtpa_at(T_r / kL)
        J = (mr["i"] / np.sqrt(2) * (C["Nt0"] / C["a0"]) / self.st["A_cu"] / 1e6) if mr else np.inf
        out["J_rated"] = J
        viol["J"] = J / C["J_max"] - 1
        # KPI 12
        Tk = C["T_kpi"] * (1 + C["k_b"])
        r = self.opt_point(C["n_kpi"], w_["kN"], kL, w_["R"], w_["I_lim"], T=Tk, k_fe=C["k_fe"])
        if r is None:
            viol["kpi"] = 1.0
        else:
            w = C["n_kpi"] * 2 * np.pi / 60
            P = C["T_kpi"] * w
            P_b = C["k_b"] * C["T_kpi"] * w
            eta = P / (P + r["P_cu"] + r["P_fe"] + P_b)
            out.update(eta_kpi=eta, kpi=r)
            viol["kpi"] = (C["eta_kpi"] - eta) * 100
        # demagnetisation at the current limit (reference current) and steady short circuit
        dem = self.sec["demag"]
        i_lim_ref = w_["I_lim"] * w_["kN"]
        Ig = np.array(dem["I"])
        fr = lambda key, i: float(np.interp(i, Ig, np.array(dem[key])[:, 1]))
        mg = lambda key, i: float(np.interp(i, Ig, np.array(dem[key])[:, 0]))
        pdn = np.array(dem["psi_d_negId"])
        Ich = float(np.interp(0.0, pdn[::-1], Ig[::-1])) if pdn.min() < 0 else Ig[-1] * 1.5  # psi_d(-Id) = 0
        Ich = (dem["psi_m150"] / ((dem["psi_m150"] - pdn[0]) / Ig[0])) if pdn.min() >= 0 else Ich
        out["demag"] = dict(i_lim_ref=i_lim_ref, negId=mg("negId", i_lim_ref), mtpa=mg("mtpa", i_lim_ref),
                            sc=mg("negId", Ich), I_ch_ref=Ich, I_ch=Ich / w_["kN"],
                            frac=max(fr("negId", i_lim_ref), fr("mtpa", i_lim_ref), fr("negId", Ich)))
        viol["demag"] = out["demag"]["frac"] / C["demag_tol"] - 1 if out["demag"]["frac"] > 0 else \
            1 - min(out["demag"]["negId"], out["demag"]["mtpa"], out["demag"]["sc"])
        if i_lim_ref > Ig[-1] or Ich > Ig[-1]:
            viol["demag_range"] = max(i_lim_ref, Ich) / Ig[-1] - 1
        out["viol"] = viol
        return out

    def shortest(self, tol=0.5):
        """shortest feasible L (bisection on the L-independent... monotone requirements); returns (best dict, feasible)"""
        f = lambda L: self.at_length(L)
        cv = lambda o: sum(max(0.0, v) for v in o["viol"].values())
        hi = f(C["L_max"])
        if cv(hi) > 0:                        # infeasible at every L? -> the least violated length guides the search
            cands = [hi] + [f(L) for L in np.arange(60.0, C["L_max"], 20.0)]
            best = min(cands, key=cv)
            if cv(best) > 0:
                return best, False
            hi = best
            lo_L, hi_L = best["L"] - 20.0, best["L"]
            while hi_L - lo_L > tol:
                mid = 0.5 * (lo_L + hi_L)
                o = f(mid)
                if cv(o) == 0:
                    hi_L, hi = mid, o
                else:
                    lo_L = mid
            return hi, True
        lo_L, hi_L = C["L_min"], C["L_max"]
        lo = f(lo_L)
        if cv(lo) == 0:
            return lo, True
        while hi_L - lo_L > tol:
            mid = 0.5 * (lo_L + hi_L)
            o = f(mid)
            if cv(o) == 0:
                hi_L, hi = mid, o
            else:
                lo_L = mid
        return hi, True


def objectives(sec):
    """(f, cv, info): f = [L mm, magnet kg], cv = constraint violation (0 = feasible)"""
    if not sec.get("ok_geom"):
        return [1e3, 1e2], 100.0 + sum(max(0.0, v) for v in sec["geom_viol"].values()), {}
    cv_s = max(0.0, sec["sigma_ucl_MPa"] * 1e6 / C["sigma_lim"] - 1)
    if "psi_d" not in sec:
        return [1e3, 1e2], 10.0 + 10 * cv_s, {}
    sz = Sizing(sec)
    best, feas = sz.shortest()
    cv = sum(max(0.0, v) for v in best["viol"].values()) + 10 * cv_s
    info = {k: v for k, v in best.items() if k not in ("kpi",)}
    info["kpi"] = best.get("kpi")
    return [best["L"], best["m_mag"]], cv, info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", default=None, help="parameter JSON (default: V0-like layout)")
    ap.add_argument("--out", default="section.json")
    a = ap.parse_args()
    x = json.load(open(a.x)) if a.x else dict(rp.V0_LIKE)
    sec = section(x, verbose=True)
    json.dump(sec, open(a.out, "w"))
    f, cv, info = objectives(sec)
    print(json.dumps(dict(f=f, cv=cv, info=info), indent=1, default=float))
