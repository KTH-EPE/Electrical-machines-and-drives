# -*- coding: utf-8 -*-
"""
Topology-free rotor evaluation (D5.5 proof of concept): any rotor pole given as a pocket list

    pk = [(kind, complex polygon [mm], magnetisation angle [rad] or None)],  kind in {"magnet", "void"}

in the pole frame (d axis on +x, the whole pole -22.5 .. +22.5 deg; magnets = rectangular blocks, magnetisation
pointing to +x on the N pole). The same chain as the parametric optimisation (opt/evaluate.py) is reused:
generic geometry checks -> centrifugal stress (24 360 rpm, unbonded magnets, UCL calibration) -> in-house FE maps,
core-loss coefficients, demagnetisation 150 C -> sizing (IPOPT, k_fe 1.7: L, winding, 0-100 km/h, base speed, J,
KPI 12, demag) -> WLTC Cl.3 motor loss [Wh/km] at the chosen L and winding (every cycle point loss-minimised, IPOPT).

Sources of pockets: pyleecan hole families (topo/families.py), the opt rotor (opt.rotor_param) and VAE-decoded
images after legalisation (topo/legalise.py).
"""
from __future__ import annotations

import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, join(ROOT, "src"))

from opt.evaluate import C, stator_props, em_maps, Sizing      # noqa: E402

R_R, R_I = 80.898036, 32.5           # rotor outer / inner radius [mm]
POLE = 22.5                          # half pole [deg]
# manufacturability rules (UCL advised minima, 2026-11-30, applied topology-free)
RULES = dict(bridge=1.0,             # iron between any pocket and the rotor surface [mm]
             web=1.0,                # iron between two separate pockets (posts, ribs) [mm] (v2A 1.01, v2B 1.12;
                                     # UCL advised 1.3-2.4 mm at given posts: the stress FE decides)
             interpolar=1.5,         # pocket to the q axis (half the interpolar rib) [mm]
             hub=6.0,                # pocket to the shaft bore R_i [mm]
             mag_min=(2.0, 3.0),     # magnet thickness, length minimum [mm]
             area=(60.0, 450.0))     # magnet area per pole [mm2] (V0 235, v2B 185)


# ============================================================================ geometry
def poly_area(z):
    return 0.5 * float(np.sum(z.real * np.roll(z.imag, -1) - np.roll(z.real, -1) * z.imag))


def magnet_area(pk):
    return sum(abs(poly_area(p)) for k, p, _ in pk if k == "magnet")


def _dense(z, h=0.1):
    z = np.asarray(z, complex)
    out = []
    for a, b in zip(z, np.roll(z, -1)):
        n = max(int(np.ceil(abs(b - a) / h)), 1)
        out.append(a + (b - a) * np.arange(n) / n)
    return np.concatenate(out)


def groups(pk, tol=0.05):
    """connected pockets (a magnet and the voids touching it form one pocket): list of index lists"""
    from scipy.spatial import cKDTree
    D = [_dense(p) for _, p, _ in pk]
    T = [cKDTree(np.c_[d.real, d.imag]) for d in D]
    n = len(pk)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if T[j].query(np.c_[D[i].real, D[i].imag])[0].min() < tol:
                par[f(i)] = f(j)
    g = {}
    for i in range(n):
        g.setdefault(f(i), []).append(i)
    return list(g.values()), D


def checks_generic(pk, rules=RULES):
    """manufacturability of any pocket layout; returns (violations [mm or relative, > 0 = violated], measures)"""
    from scipy.spatial import cKDTree
    G, D = groups(pk)
    P = [np.concatenate([D[i] for i in g]) for g in G]
    r_max = max(np.abs(p).max() for p in P)
    r_min = min(np.abs(p).min() for p in P)
    web = np.inf
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            web = min(web, cKDTree(np.c_[P[b].real, P[b].imag]).query(np.c_[P[a].real, P[a].imag])[0].min())
    allp = np.concatenate(P)
    th = np.radians(POLE)
    d_q = min(np.abs(np.sin(th) * allp.real - np.cos(th) * allp.imag).min(),
              np.abs(np.sin(th) * allp.real + np.cos(th) * allp.imag).min())
    inside = bool(np.all(np.abs(np.angle(allp)) < th))
    mags = [p for k, p, _ in pk if k == "magnet"]
    tmin, lmin = np.inf, np.inf
    for m in mags:
        e = np.abs(np.diff(np.r_[m, m[:1]]))
        if len(m) == 4:
            tmin, lmin = min(tmin, e.min()), min(lmin, e.max())
        else:                                                    # discretised magnet: principal extents
            X = np.c_[m.real, m.imag] - [m.real.mean(), m.imag.mean()]
            V = np.linalg.svd(X, full_matrices=False)[2]
            ext = np.ptp(X @ V.T, axis=0)                          # extents along the principal axes
            tmin, lmin = min(tmin, ext.min()), min(lmin, ext.max())
    A = magnet_area(pk)
    meas = dict(bridge=R_R - r_max, web=float(web), interpolar=float(d_q), hub=r_min - R_I, inside_pole=inside,
                n_pockets=len(G), n_magnets=len(mags), t_mag_min=float(tmin), l_mag_min=float(lmin), mag_area=A)
    viol = dict(bridge=rules["bridge"] - meas["bridge"], web=rules["web"] - meas["web"] if len(G) > 1 else -1.0,
                interpolar=rules["interpolar"] - meas["interpolar"], hub=rules["hub"] - meas["hub"],
                pole=0.0 if inside else 1.0, magnets=0.0 if mags else 1.0,
                t_mag=rules["mag_min"][0] - tmin, l_mag=rules["mag_min"][1] - lmin,
                area_lo=(rules["area"][0] - A) / rules["area"][0], area_hi=(A - rules["area"][1]) / rules["area"][1])
    return {k: float(v) for k, v in viol.items()}, meas


def holes_m(pk):
    """pocket list [mm] -> MEC / rasteriser holes [m]"""
    return [(k, np.asarray(p) * 1e-3, a) for k, p, a in pk]


def image(pk, **kw):
    from mec.opt_bridge import image_from_holes
    return image_from_holes(holes_m(pk), **kw)


# ============================================================================ FE chain
def section_pk(pk, w_t=C["w_t0"], d_s=0.0, skip_em_if=1.15, em=True, verbose=False):
    """opt.evaluate.section for a pocket list (same keys, so opt.evaluate.Sizing / objectives work unchanged)"""
    from opt.stress import rotor_stress
    t0 = time.time()
    res = dict(x=dict(w_t=w_t, d_s=d_s), ok_geom=False, pockets=to_json(pk))
    G, sp = stator_props(w_t, d_s)
    res["stator"] = sp
    viol, meas = checks_generic(pk)
    res["geom_viol"], res["geom"] = viol, meas
    res["magnet_area_mm2"] = magnet_area(pk)              # one pole (opt convention: x 8 poles in Sizing)
    if max(viol.values()) > 0:
        return res
    res["ok_geom"] = True
    s = rotor_stress(pk, R_R, R_I, 4, C["n_mech"], h_pocket=0.1, return_mesh=True)
    res["sigma_ucl_MPa"] = s["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"] / 1e6
    res["sigma_where_mm"] = [float(v) for v in s["where_mm"]]
    V, T = s["V"], s["T"]
    Pt = V[T]
    area = 0.5 * np.abs((Pt[:, 1, 0] - Pt[:, 0, 0]) * (Pt[:, 2, 1] - Pt[:, 0, 1]) - (Pt[:, 2, 0] - Pt[:, 0, 0]) * (Pt[:, 1, 1] - Pt[:, 0, 1]))
    r2 = (Pt[:, :, 0] ** 2 + Pt[:, :, 1] ** 2).mean(1)
    J_m = sum(8 * C["rho_m"] * abs(poly_area(p * 1e-3)) * np.mean(np.abs(p * 1e-3) ** 2) for k, p, _ in pk if k == "magnet")
    res["J_rotor_per_m"] = float(8 * C["rho_fe"] * C["Kf"] * np.sum(area * r2) + J_m)
    res["m_rotor_fe_per_m"] = float(8 * C["rho_fe"] * C["Kf"] * area.sum())
    if not em or res["sigma_ucl_MPa"] * 1e6 > skip_em_if * C["sigma_lim"]:
        res["t_section"] = time.time() - t0
        return res
    res.update(em_maps(pk, G, verbose=verbose))
    res["t_section"] = time.time() - t0
    return res


def to_json(pk):
    return [[k, [[float(z.real), float(z.imag)] for z in p], (None if a is None else float(a))] for k, p, a in pk]


def from_json(L):
    return [(k, np.array([complex(*q) for q in p]), a) for k, p, a in L]


# ============================================================================ sizing + WLTC
def solve_point(self, n, kN, kL, R, I_lim, T, k_fe, obj, init):
    ca = self.ca
    w = n * 2 * np.pi / 60 * 4
    from opt.evaluate import U_max
    U = U_max()
    opti = ca.Opti()
    x = opti.variable(2)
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
    P_cu = 1.5 * R * (Id_ ** 2 + Iq_ ** 2)
    P_fe = k_fe * kL * (self.f_core[0](X) * f + self.f_core[1](X) * f ** 2 + self.f_core[2](X) * f ** 1.5)
    opti.minimize(P_cu if obj == "mtpa" else P_cu + P_fe)
    opti.subject_to(Tm == T)
    opti.set_initial(x, init)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 1000})
    try:
        s = opti.solve()
    except RuntimeError:
        return None
    v = s.value(x)
    return dict(id_ref=float(v[0]), iq_ref=float(v[1]), T=float(s.value(Tm)), I=float(np.hypot(*v) / kN),
                P_cu=float(s.value(P_cu)), P_fe=float(s.value(P_fe)))



def mlpt_robust(sz, n, kN, kL, R, I_lim, T, k_fe):
    """loss-minimising point at torque T; if IPOPT fails from the MTPA-table start, restart from the MTPA (minimum
    current) solution and keep the lower loss (the loss minimum is never above the MTPA loss)."""
    m = sz.mtpa_at(T / kL)
    init = [m["id"], m["iq"]] if m else [-50.0, 50.0]
    r = solve_point(sz, n, kN, kL, R, I_lim, T, k_fe, "mlpt", init)
    if r is not None:
        return r
    rm = solve_point(sz, n, kN, kL, R, I_lim, T, k_fe, "mtpa", init)
    if rm is None:
        return None
    r = solve_point(sz, n, kN, kL, R, I_lim, T, k_fe, "mlpt", [rm["id_ref"], rm["iq_ref"]])
    return rm if r is None or r["P_cu"] + r["P_fe"] > rm["P_cu"] + rm["P_fe"] else r


def wltc(sz, best, key="WLTC_Cl3_53", dn=250.0, dT=2.0, robust=True):
    """WLTC Cl.3 motor loss at the chosen length / winding: cycle points of the vehicle (motor mass and J_em of the
    design), binned (dn rpm, dT Nm), each loss-minimised by IPOPT (P_cu + k_fe P_fe, voltage and current limits),
    braking at |T| (symmetric machine), bearing friction k_b. Returns Wh/km, cycle efficiency and loss split.
    robust (default since 2026-12-14): an IPOPT failure is restarted from the MTPA solution (mlpt_robust); before,
    a failed bin was counted at the maximum-torque current (v2B: 8.33 instead of 7.36 Wh/km)."""
    import vehicle_model as vm
    import mech_losses as ml
    kL = best["L"] / C["L0"]
    veh, _, _ = sz.vehicle(best["L"], best["m_mag"], sz.sec["J_rotor_per_m"], sz.st["dm_per_m"])
    c = vm.cycle_points(veh, key)
    k_b = C["k_b"]
    n = np.round(c["n"].to_numpy() / dn) * dn
    Tm = np.round(np.abs(ml.t_em(c["T"].to_numpy(), k_b)) / dT) * dT
    cache, failed = {}, 0
    for nn, tt in set(zip(n, Tm)):
        if nn <= 0 or tt <= 0:
            cache[(nn, tt)] = (0.0, 0.0)
            continue
        r = sz.opt_point(nn, best["kN"], kL, best["R"], best["I_lim"], T=tt, k_fe=C["k_fe"])
        if r is None and robust:
            r = mlpt_robust(sz, nn, best["kN"], kL, best["R"], best["I_lim"], tt, C["k_fe"])
        if r is None:
            failed += 1
            r = sz.opt_point(nn, best["kN"], kL, best["R"], best["I_lim"])        # beyond the envelope: max torque
            cache[(nn, tt)] = (np.nan, np.nan) if r is None else (1.5 * best["R"] * r["I"] ** 2, np.nan)
            continue
        cache[(nn, tt)] = (r["P_cu"], r["P_fe"])
    L = np.array([cache[(a, b)] for a, b in zip(n, Tm)])
    P_cu, P_fe = np.nan_to_num(L[:, 0]), np.nan_to_num(L[:, 1])
    P_b = ml.p_bearing(c["n"].to_numpy(), c["T"].to_numpy(), k_b)
    dt, dS = c["dt"].to_numpy(), c["dS"].to_numpy()
    P_em = c["P_em"].to_numpy()
    E_loss = float(np.sum((P_cu + P_fe + P_b) * dt)) / 3600
    E_mot = float(np.sum(np.clip(P_em, 0, None) * dt)) / 3600
    km = float(dS.sum()) / 1000
    return dict(cycle=key, Wh_km=E_loss / km, E_loss_Wh=E_loss, E_cu_Wh=float(np.sum(P_cu * dt)) / 3600,
                E_fe_Wh=float(np.sum(P_fe * dt)) / 3600, E_b_Wh=float(np.sum(P_b * dt)) / 3600, km=km,
                eta_motoring_cycle=E_mot / (E_mot + float(np.sum(((P_cu + P_fe + P_b) * dt)[P_em >= 0])) / 3600),
                n_points=len(cache), outside_envelope=failed)


def evaluate(sec):
    """sizing (opt.evaluate.Sizing.shortest) + WLTC at the shortest feasible length"""
    from opt.evaluate import objectives
    f, cv, info = objectives(sec)
    if not info or "kN" not in info:
        return dict(f=f, cv=cv, info=info)
    sz = Sizing(sec)
    info["wltc"] = wltc(sz, info)
    return dict(f=f + [info["wltc"]["Wh_km"]], cv=cv, info=info)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="evaluate one pocket layout (JSON from topo.families / legalise) or the "
                                             "opt rotor of a parameter JSON (check against opt.evaluate)")
    ap.add_argument("src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--opt", action="store_true", help="src is an opt parameter JSON (x) -> rotor_param pockets")
    a = ap.parse_args()
    D = json.load(open(a.src))
    if a.opt:
        from opt import rotor_param as rp
        x = D.get("x", D)
        q = {k: v for k, v in x.items() if k not in ("w_t", "d_s")}
        pk = rp.pockets(rp.build(q))
        w_t, d_s = x.get("w_t", C["w_t0"]), x.get("d_s", 0.0)
    else:
        pk, w_t, d_s = from_json(D["pockets"]), D["w_t"], D["d_s"]
    sec = section_pk(pk, w_t, d_s, verbose=True)
    ev = evaluate(sec) if sec.get("ok_geom") else dict(viol=sec["geom_viol"])
    out = dict(sec=sec, ev=ev)
    if a.out:
        json.dump(out, open(a.out, "w"), default=float)
    print(json.dumps(dict(geom=sec.get("geom"), sigma=sec.get("sigma_ucl_MPa"), f=ev.get("f"), cv=ev.get("cv"),
                          wltc=(ev.get("info") or {}).get("wltc"), eta_kpi=(ev.get("info") or {}).get("eta_kpi"),
                          t=sec.get("t_section")), indent=1, default=float))
