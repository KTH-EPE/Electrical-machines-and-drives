# -*- coding: utf-8 -*-
"""
Parametric IPM rotor pole (V0 topology: outer V layer + inner U layer = bottom segment S + arm A), upper half pole
in the pole frame (d-axis on +x, mm), mirrored to the lower half. Generalises src/rotor_layout_v1 (V0 magnets moved)
to free magnet sizes and positions for the shape optimisation (helper functions copied from rotor_v1.py).

Parameters (mm, deg):
  V : wV x tV magnet, axis angle phiV (from +x), inner-end centre at (xV, D/2 + E_V); xV such that the outermost
      magnet corner lies hV below the bridge line R_r - t_br (room for the outer void)
  S : wS x tS magnet, axis angle phiS,            inner-end centre at (xS, C/2 + E_S)
  A : tA thick, axis angle phiA, inner-end centre = S outer-end centre + (B + gB) * bisector(u_S, u_A); length wA such
      that the outermost corner lies hA below R_r - t_br
  D, C : centre posts of V and S (void cut y = D/2, C/2);  B : post between S and A (two parallel cuts, normal =
  bisector);  t_br : outer bridges (V and A outer voids keep t_br below the rotor surface)
  fillets r_E (V outer void, corner at the air gap; cut tilted tiltE), r_A (A outer void), r_c (other corners)
Magnetisation perpendicular to each magnet, pointing to +x (N pole on +d), mirrored magnets mirrored.
"""
import numpy as np

MIN_FLAT = 0.05
E_V, E_S = 1.8, 1.5                    # magnet inner end to centre-post cut (V0: 1.82, 1.49 mm)

DEFAULTS = dict(r_c=1.0, r_A=2.2, r_E=2.0, tiltE=30.0, tiltA=0.0, R_r=80.898036, R_i=32.5)

# V0 equivalent (magnets of V0, measured from rotor_v1.MAG0)
V0_LIKE = dict(wV=10.792, tV=2.785, phiV=75.71, hV=0.618, wS=7.542, tS=4.515, phiS=78.66, xS=63.084,
               hA=1.318, tA=4.515, phiA=54.25, qA=4.403, gB=3.62, psiB=12.2, D=1.10, C=1.32, B=1.10, t_br=1.10)


def _rmax(m):
    return np.hypot(m[:, 0], m[:, 1]).max()


def _solve(fun, lo, hi, target, n=60):
    """bisection for an increasing fun(v) = target on [lo, hi]; None if out of range"""
    if fun(lo) > target or fun(hi) < target:
        return None
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if fun(mid) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def rect(p_in, u, w, t):
    """magnet corners: inner end centre p_in, axis u, length w, thickness t (CCW)"""
    n = np.array([-u[1], u[0]])
    return np.array([p_in - n * t / 2, p_in + u * w - n * t / 2, p_in + u * w + n * t / 2, p_in + n * t / 2])


def unit(deg):
    a = np.radians(deg)
    return np.array([np.cos(a), np.sin(a)])


def mag_dir(u):
    """magnetisation normal to the axis u, with positive x"""
    n = np.array([u[1], -u[0]])
    return n if n[0] >= 0 else -n


def build(q):
    """q: parameter dict (DEFAULTS filled in). Returns dict(mag, mdir, void, ok, notes)"""
    p = dict(DEFAULTS, **q)
    R_R = p["R_r"]
    D, C, B, t_br = p["D"], p["C"], p["B"], p["t_br"]
    r_c, r_A, r_E = p["r_c"], p["r_A"], p["r_E"]
    uV, uS = unit(p["phiV"]), unit(p["phiS"])
    uA = unit(p.get("phiA", p["phiS"] - 25.0))
    r_lim = R_R - t_br
    if "xV" not in p:
        yV = D / 2 + E_V
        xV = _solve(lambda x: _rmax(rect(np.array([x, yV]), uV, p["wV"], p["tV"])), 20.0, R_R, r_lim - p["hV"])
        if xV is None:
            raise ValueError("V magnet does not fit")
        p["xV"] = xV
    mags = dict(V=rect(np.array([p["xV"], D / 2 + E_V]), uV, p["wV"], p["tV"]),
                S=rect(np.array([p["xS"], C / 2 + E_S]), uS, p["wS"], p["tS"]))
    bis = unit(p["phiS"] - p.get("psiB", 12.0))         # direction S outer end -> A inner end (V0: ~12 deg below u_S)
    s_out = np.array([p["xS"], C / 2 + E_S]) + uS * p["wS"]
    gSA = p["gSA"] if "gSA" in p else p["B"] + p["gB"]          # gB: S-to-A distance beyond the post B
    a_in = s_out + gSA * bis
    def arm(phi):
        u = unit(phi)
        w = _solve(lambda w: _rmax(rect(a_in, u, w, p["tA"])), 1.0, 40.0, r_lim - p["hA"])
        return u, w

    if "phiA" not in p:          # arm angle such that its corner nearest the q-axis keeps the clearance qA
        nq = np.array([-np.sin(np.pi / 8), np.cos(np.pi / 8)])

        def qdist(phi):
            u, w = arm(phi)
            if w is None:
                return -1e3
            return -(rect(a_in, u, w, p["tA"]) @ nq).max()          # distance below the q-axis line (> 0 inside)
        phis = np.linspace(20.0, 89.0, 70)
        d = np.array([qdist(f) for f in phis])
        ok = np.flatnonzero(d >= p["qA"])
        if len(ok) == 0:
            raise ValueError("A arm cannot keep qA")
        k = ok[-1]                                                     # steepest arm that keeps the clearance
        lo, hi = phis[k], phis[min(k + 1, len(phis) - 1)]
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if qdist(mid) >= p["qA"] else (lo, mid)
        p["phiA"] = lo
        uA = unit(lo)
    if "wA" not in p:
        u_, wA = arm(p["phiA"])
        if wA is None:
            raise ValueError("A magnet does not fit")
        p["wA"] = wA
    uA = unit(p["phiA"])
    mags["A"] = rect(a_in, uA, p["wA"], p["tA"])
    out = dict(mag=mags, mdir={k: mag_dir(u) for k, u in (("V", uV), ("S", uS), ("A", uA))}, void={}, ok=True, notes=[])
    E = {k: ends_of(mags[k], k) for k in mags}
    # ends_of picks the outer end by radius (V, A) / by y (S); force the axis direction of the parameters
    for k, u in (("V", uV), ("S", uS), ("A", uA)):
        if E[k]["out_dir"] @ u < 0:
            E[k]["inner"], E[k]["outer"] = E[k]["outer"], E[k]["inner"]
            E[k]["inner_mid"], E[k]["outer_mid"] = E[k]["outer_mid"], E[k]["inner_mid"]
            E[k]["out_dir"] = -E[k]["out_dir"]

    def end_cut(k, p0, n):
        m = mags[k]; i, j = E[k]["inner"]
        u = -E[k]["out_dir"]
        a2, b2, ta, tb = cut(m[i], m[j], u, p0, n)
        return m[i], m[j], a2, b2, ta, tb

    a, b, a2, b2, ta, tb = end_cut("V", np.array([0, D / 2]), np.array([0, 1.0]))
    out["void"]["V_in"] = void_poly(a, b, a2, b2, r_c, r_c) + (min(ta, tb),)
    out["void"]["V_out"] = outer_void(mags["V"], E["V"], t_br, r_E, r_c, p.get("tiltE", 0.0), R_R=R_R)
    a, b, a2, b2, ta, tb = end_cut("S", np.array([0, C / 2]), np.array([0, 1.0]))
    out["void"]["S_in"] = void_poly(a, b, a2, b2, r_c, r_c) + (min(ta, tb),)
    nB = bis
    s_end = max(nB @ mags["S"][i] for i in E["S"]["outer"])
    a_end = min(nB @ mags["A"][i] for i in E["A"]["inner"])
    out["gapB"] = a_end - s_end
    mid = 0.5 * (s_end + a_end)
    l1, l2 = mid - B / 2, mid + B / 2
    i, j = E["S"]["outer"]
    a2_, b2_, ta, tb = cut(mags["S"][i], mags["S"][j], E["S"]["out_dir"], nB * l1, nB)
    out["void"]["S_out"] = void_poly(mags["S"][i], mags["S"][j], a2_, b2_, r_c, r_c) + (min(ta, tb),)
    i, j = E["A"]["inner"]
    a2_, b2_, ta, tb = cut(mags["A"][i], mags["A"][j], -E["A"]["out_dir"], nB * l2, nB)
    out["void"]["A_in"] = void_poly(mags["A"][i], mags["A"][j], a2_, b2_, r_c, r_c) + (min(ta, tb),)
    out["void"]["A_out"] = outer_void(mags["A"], E["A"], t_br, r_A, r_c, p.get("tiltA", 0.0), R_R=R_R)
    for k, v in out["void"].items():
        if not np.all(np.isfinite(v[0])):
            raise ValueError("degenerate void " + k)
    out["p"] = p
    return out


def pockets(g):
    """pole-frame pocket list for geom.build_sector / stress.rotor_stress: [(kind, complex poly, mag angle rad)]"""
    res = []
    for low in (False, True):
        f = mirror if low else (lambda x: x)
        for k in "VSA":
            m = f(g["mag"][k])
            d = g["mdir"][k] * (np.array([1, -1]) if low else 1)
            res.append(("magnet", m[:, 0] + 1j * m[:, 1], float(np.arctan2(d[1], d[0]))))
        for k, v in g["void"].items():
            q = f(v[0])
            res.append(("void", q[:, 0] + 1j * q[:, 1], None))
    return res


def magnet_area(g):
    """magnet area of one pole [mm2]"""
    return 2 * sum(np.linalg.norm(m[1] - m[0]) * np.linalg.norm(m[2] - m[1]) for m in g["mag"].values())


def checks(g, rib_min=1.5, inter_min=1.5, hub_min=6.0, end_min=0.3):
    """geometric feasibility; returns (violations dict >0 = violated [mm], measures)"""
    from scipy.spatial import cKDTree
    p = g["p"]
    R_R, R_i = p["R_r"], p["R_i"]
    V = {k: v[0] for k, v in g["void"].items()}
    pk = {k: np.vstack([V[k + "_in"], dense(g["mag"][k]), V[k + "_out"]]) for k in "VSA"}
    d = lambda X, Y: cKDTree(Y).query(X)[0].min()
    meas = dict(D=2 * V["V_in"][:, 1].min(), C=2 * V["S_in"][:, 1].min(), B=d(V["S_out"], V["A_in"]),
                bridge_E=R_R - np.hypot(*V["V_out"].T).max(), bridge_A=R_R - np.hypot(*V["A_out"].T).max(),
                rib_UV=min(d(pk["V"], pk["A"]), d(pk["V"], pk["S"])),
                interpolar=min_dist_to_line(pk["A"], 22.5),
                r_in=min(np.hypot(*pk["S"].T).min(), np.hypot(*pk["V"].T).min()),
                gapB=g["gapB"],
                void_len=min(v[-1] for v in g["void"].values()),
                fillet_ok=all(bool(v[2]) for v in g["void"].values()),
                mag_r_max=max(np.hypot(*m.T).max() for m in g["mag"].values()))
    viol = dict(rib=rib_min - meas["rib_UV"], inter=inter_min - meas["interpolar"],
                hub=R_i + hub_min - meas["r_in"], post_B=p["B"] + 2 * end_min - meas["gapB"],
                ends=end_min - meas["void_len"], fillet=0.0 if meas["fillet_ok"] else 1.0,
                bridges=max(abs(meas["bridge_E"] - p["t_br"]), abs(meas["bridge_A"] - p["t_br"])) - 0.05,
                lowhalf=max(-V["V_in"][:, 1].min(), -V["S_in"][:, 1].min()))
    return viol, meas


def rot(p, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ R.T


def ends_of(m, name):
    """corner pairs at the two ends and the outward axis direction (towards 'outer' end)"""
    # long sides: pick the two short edges
    e = [(i, (i + 1) % 4, np.linalg.norm(m[(i + 1) % 4] - m[i])) for i in range(4)]
    short = sorted(e, key=lambda x: x[2])[:2]
    c = [((m[i] + m[j]) / 2, (i, j)) for i, j, _ in short]
    # outer end = larger radius for V and A, larger y for S
    key = (lambda q: q[0][1]) if name == 'S' else (lambda q: np.hypot(*q[0]))
    inner, outer = sorted(c, key=key)
    u = outer[0] - inner[0]; u /= np.linalg.norm(u)
    return dict(inner=inner[1], outer=outer[1], out_dir=u, inner_mid=inner[0], outer_mid=outer[0])


def cut(a, b, u, p0, n):
    """extend corners a, b along u to the line {x: n.(x - p0) = 0}"""
    ta = n @ (p0 - a) / (n @ u); tb = n @ (p0 - b) / (n @ u)
    return a + ta * u, b + tb * u, ta, tb


def fillet_arc(p_prev, p, p_next, r, npts=24):
    """fillet at corner p between edges p_prev->p and p->p_next; returns arc points (start..end) and data"""
    v1 = p_prev - p; v2 = p_next - p
    l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
    v1, v2 = v1 / l1, v2 / l2
    phi = np.arccos(np.clip(v1 @ v2, -1, 1))            # interior angle
    t = r / np.tan(phi / 2)                               # tangent length
    ok = t <= min(l1, l2) + 1e-9
    t1 = p + v1 * t; t2 = p + v2 * t
    bis = (v1 + v2); bis /= np.linalg.norm(bis)
    c = p + bis * r / np.sin(phi / 2)
    a1 = np.arctan2(*(t1 - c)[::-1]); a2 = np.arctan2(*(t2 - c)[::-1])
    da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
    arc = c + r * np.c_[np.cos(a1 + np.linspace(0, da, npts)), np.sin(a1 + np.linspace(0, da, npts))]
    return arc, dict(c=c, r=r, t1=t1, t2=t2, ok=ok, t=t, lmin=min(l1, l2))


def void_poly(a, b, a2, b2, rad_a2, rad_b2, npts=24):
    """void a -> b -> b2 -> a2 (a, b on the magnet end; a2, b2 on the cut), fillets at a2 and b2.
    returns dense outline, primitive list [('seg', p, q) | ('arc', p, q, c, r)], feasibility"""
    L_end = np.linalg.norm(a2 - b2)
    # the two fillets share the cut edge: if they do not fit, keep the larger radius and shrink the smaller one
    for _ in range(2):
        arc_b, fb = fillet_arc(b, b2, a2, rad_b2, npts)
        arc_a, fa = fillet_arc(b2, a2, a, rad_a2, npts)
        excess = fa['t'] + fb['t'] - (L_end - MIN_FLAT)
        if excess <= 0:
            break
        if rad_a2 >= rad_b2:
            rad_b2 = max(0.0, rad_b2 * (1 - excess / max(fb['t'], 1e-9)))
        else:
            rad_a2 = max(0.0, rad_a2 * (1 - excess / max(fa['t'], 1e-9)))
    pts = np.vstack([a, b, arc_b, arc_a])
    prim = [('seg', a, b), ('seg', b, fb['t1']), ('arc', fb['t1'], fb['t2'], fb['c'], rad_b2),
            ('seg', fb['t2'], fa['t1']), ('arc', fa['t1'], fa['t2'], fa['c'], rad_a2), ('seg', fa['t2'], a)]
    ok = fa['ok'] and fb['ok'] and fa['t'] + fb['t'] <= L_end + 1e-9
    fa['L_end'] = fb['L_end'] = L_end
    return pts, prim, ok, (fa, fb)


MIN_FLAT = 0.05   # [mm] straight piece left between two fillets on one cut edge


def outer_void(m, e, t_br, r_big, r_small, tilt=0.0, tol=1e-4, R_R=80.898036):
    """void at the air-gap end: cut normal to the axis, position so that the filleted outline stays t_br
    below the rotor surface; the corner nearer the surface gets r_big"""
    i, j = e['outer']; u = e['out_dir']
    a, b = m[i], m[j]
    if np.hypot(*a) < np.hypot(*b):                    # a = corner nearer the air gap -> big fillet there
        a, b = b, a
    # tilted cut: rotate the cut normal so that the corner with the big fillet becomes obtuse
    n = u
    if tilt:
        cands = []
        for sgn in (1, -1):
            nn = rot(u[None], sgn * tilt)[0]
            a2, b2, _, _ = cut(a, b, u, 0.5 * (a + b) + 2.0 * u, nn)
            v1 = b2 - a2; v2 = a - a2
            cands.append((np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)), sgn))
        n = rot(u[None], max(cands)[1] * tilt)[0]
    lo, hi = 0.0, 15.0
    best = None
    for _ in range(60):
        t = 0.5 * (lo + hi)
        p0 = 0.5 * (a + b) + t * u
        a2, b2, ta, tb = cut(a, b, u, p0, n)
        pts, prim, ok, fil = void_poly(a, b, a2, b2, r_big, r_small)
        rmax = np.hypot(*pts.T).max()
        if rmax > R_R - t_br:
            hi = t
        else:
            lo = t; best = (pts, prim, ok, fil, min(ta, tb))
    if best is None:
        a2, b2, ta, tb = cut(a, b, u, 0.5 * (a + b), u)
        pts, prim, ok, fil = void_poly(a, b, a2, b2, r_big, r_small)
        best = (pts, prim, False, fil, 0.0)
    return best


def mirror(pts):
    return pts * np.array([1, -1])


def min_dist_to_line(X, ang_deg):
    a = np.radians(ang_deg); n = np.array([-np.sin(a), np.cos(a)])
    return (np.abs(X @ n)).min() if (X @ n).max() < 0 else -1


def dense(m, n=50):
    return np.vstack([m[k] + np.linspace(0, 1, n)[:, None] * (m[(k + 1) % 4] - m[k]) for k in range(4)])


V0_PARAMS = dict(D=1.10, C=1.32, B=1.10, t_br=1.10, r_c=0.0, r_A=0.0, r_E=0.0,
                 dV=0, sV=0, dS=0, sS=0, dA=0, sA=0)

