# -*- coding: utf-8 -*-
"""
IPMSM one pole-pair sector (S = 2 pi / p, periodic) for the in-house FE (fem.SectorFE).

Stator: the 45 deg one-pole stator of a jmag/kth_design geometry JSON (lines + arcs, coil regions with phase, sign,
turns), copied to the next pole with the coil signs reversed (anti-periodic per pole = periodic per pole pair).
Rotor: pockets given per pole in the pole frame (d-axis on +x, mm, complex polylines):
    [("magnet", poly, mag_angle_rad), ("void", poly, None), ...]
pole k is centred at d_k = d0 + k * pi / p and magnetised with sign (-1)^k.
Air gap: rotor mesh up to r1, sliding band r1..r2 (Nb segments), stator mesh from r2.
Units in the FE: metres.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path

from .pslg import PSLG

MM = 1e-3


@dataclass
class PartMesh:
    nodes: np.ndarray
    tris: np.ndarray
    mat: np.ndarray              # 0 air, 1 iron, 2 magnet (rotor)
    cond: np.ndarray
    band_nodes: np.ndarray
    dirichlet: np.ndarray
    per_master: np.ndarray
    per_slave: np.ndarray
    area: np.ndarray = None
    cond_area: np.ndarray = None
    Brvec: np.ndarray = None     # (T, 2) remanence direction x |Br| for magnet elements
    magnet_id: np.ndarray = None # (T,) magnet index (-1 elsewhere)

    def finish(self, ncond):
        P = self.nodes[self.tris]
        self.area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                                 - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        sel = self.cond >= 0
        self.cond_area = np.bincount(self.cond[sel], weights=self.area[sel], minlength=ncond)


@dataclass
class SectorGeometry:
    p: int
    S: float
    Nb: int
    r1: float
    r2: float
    L: float
    stator: PartMesh
    rotor: PartMesh
    coil_wind: np.ndarray        # (ncoil, 3) signed conductors per coil region and phase
    Npcp: int
    d0: float                    # angle of the d-axis of pole 0 at rotor position 0 [rad]
    theta_U: float               # electrical angle of the U-phase MMF axis [rad, electrical]
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
def _arc_pts(c, r, a0, a1, h, sag):
    da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    dth = min(h / r, 2 * np.arccos(max(1 - sag / r, -1)), np.pi / 18)
    n = max(1, int(np.ceil(abs(da) / dth)))
    t = a0 + da * np.linspace(0, 1, n + 1)
    return c + r * np.exp(1j * t)



def _edge_pts(e, h_of_r, sag, rot=1.0):
    p1 = complex(*e["p1"]) * MM * rot
    p2 = complex(*e["p2"]) * MM * rot
    if e["type"] == "line":
        return np.array([p1, p2])
    c = complex(*e["c"]) * MM * rot
    r = e["r"] * MM
    h = float(h_of_r(np.array([abs(c) if abs(c) > 1e-6 else r]))[0])
    z = _arc_pts(c, r, np.angle(p1 - c), np.angle(p2 - c), h, sag)
    z[0], z[-1] = p1, p2
    return z


def _region_poly(sk, reg, rot=1.0, n_arc=24):
    """closed outline (complex, m) of a JSON region: chain its edges"""
    segs = []
    for i in reg["edges"]:
        e = sk["edges"][i]
        if e["type"] == "line":
            segs.append(np.array([complex(*e["p1"]), complex(*e["p2"])]) * MM * rot)
        else:
            c = complex(*e["c"]); p1 = complex(*e["p1"]); p2 = complex(*e["p2"])
            a1, a2 = np.angle(p1 - c), np.angle(p2 - c)
            da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
            t = a1 + da * np.linspace(0, 1, n_arc)
            z = c + e["r"] * np.exp(1j * t)
            z[0], z[-1] = p1, p2                       # exact end points (r is rounded in the JSON)
            segs.append(z * MM * rot)
    chain = list(segs.pop(0))
    while segs:
        for k, s in enumerate(segs):
            if abs(s[0] - chain[-1]) < 1e-9:
                chain += list(s[1:]); segs.pop(k); break
            if abs(s[-1] - chain[-1]) < 1e-9:
                chain += list(s[::-1][1:]); segs.pop(k); break
        else:
            raise RuntimeError("cannot chain region %s" % reg["name"])
    return np.array(chain)


def _inside(poly, pts):
    return Path(np.c_[poly.real, poly.imag]).contains_points(np.c_[pts.real, pts.imag])


def _boundary_sets(nodes, S, Rband, Nb, tol=1e-9):
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    th = np.arctan2(nodes[:, 1], nodes[:, 0])
    th = np.where(th < -1e-9, th + 2 * np.pi, th)
    band = np.where(np.abs(r - Rband) < tol)[0]
    band = band[np.argsort(th[band])]
    if len(band) != Nb + 1 or abs(th[band[0]]) > 1e-6:
        raise RuntimeError(f"band nodes {len(band)} != {Nb + 1}")
    on0 = np.where((np.abs(nodes[:, 1]) < tol) & (nodes[:, 0] > 0))[0]
    zS = nodes[:, 0] * np.cos(S) + nodes[:, 1] * np.sin(S)
    dS = np.abs(-nodes[:, 0] * np.sin(S) + nodes[:, 1] * np.cos(S))
    onS = np.where((dS < tol) & (zS > 0))[0]
    on0 = on0[np.argsort(r[on0])]
    onS = onS[np.argsort(r[onS])]
    if len(on0) != len(onS) or np.max(np.abs(r[on0] - r[onS])) > 1e-8:
        raise RuntimeError(f"periodic edges do not match: {len(on0)} vs {len(onS)}")
    return band, on0, onS, r


def _clip_wedge(z, a0, a1, tol=1e-12):
    """parts of the polyline z (complex) with a0 <= angle <= a1 (angles in (-pi, pi]); crossing points inserted"""
    def ang(w):
        return np.angle(w)
    out, cur = [], []
    inside = lambda w: a0 - 1e-12 <= ang(w) <= a1 + 1e-12
    for k in range(len(z)):
        w = z[k]
        if k > 0:
            u = z[k - 1]
            # crossings of the segment u-w with the rays a0, a1
            for a in (a0, a1):
                d = np.exp(1j * a)
                # solve u + t (w - u) = s d, t in (0,1), s > 0
                M = np.array([[(w - u).real, -d.real], [(w - u).imag, -d.imag]])
                if abs(np.linalg.det(M)) < 1e-30:
                    continue
                t, s_ = np.linalg.solve(M, [-u.real, -u.imag])
                if 1e-12 < t < 1 - 1e-12 and s_ > 0:
                    pc = s_ * d
                    if abs(abs(u) - abs(w)) < 1e-9 * abs(u):      # chord of an arc about the origin: snap
                        pc = abs(u) * d
                    if inside(u):
                        cur.append(pc); out.append(np.array(cur)); cur = []
                    else:
                        cur = [pc]
        if inside(w):
            cur.append(w)
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return [c for c in out if len(c) >= 2]


# ---------------------------------------------------------------------------------------------
def build_sector(geom_json, pockets, L=None, Br=None, Nb=360, h_gap=0.35e-3, grade=0.08, h_rotor=1.2e-3,
                 h_stator=2.5e-3, sag=1.5e-5, q=28.0, verbose=False, turns=None, Npcp=None):
    """geom_json: path or dict (jmag/kth_design/*_geometry.json, provides the stator, coils, radii)
    pockets  : rotor pockets of one pole (see module doc); Br: remanence [T] (default: JSON magnet)"""
    G = json.load(open(geom_json)) if isinstance(geom_json, str) else geom_json
    m = G["machine"]
    p, Zs = m["p"], m["Zs"]
    S = 2 * np.pi / p
    pole = np.pi / p
    Rr, Rri = m["rotor_Rext"] * MM, m["rotor_Rint"] * MM
    Rsi, Rso = m["stator_Rint"] * MM, m["stator_Rext"] * MM
    g = Rsi - Rr
    r1, r2 = Rr + g / 3, Rr + 2 * g / 3
    L = (L if L is not None else m["L_stack"]) * MM
    Br = Br if Br is not None else m["magnet"]["Br"]
    rg = 0.5 * (Rr + Rsi)
    d0 = G["alignment"]["d_axis_pole0_deg"] * np.pi / 180 if "alignment" in G else pole / 2

    def h_r(r):
        return np.minimum(h_gap + grade * np.abs(r - rg), np.where(r < rg, h_rotor, h_stator))

    # ---------------- stator ----------------
    st = [s for s in G["sketches"] if s["name"] == "Stator"][0]
    co = [s for s in G["sketches"] if s["name"] == "Coil"][0]
    rots = [np.exp(1j * k * pole) for k in range(2)]
    # stator mesh = one wedge of W = 2 pi p / (2 Zs ... ) replicated: 60 deg el (3 slots for q = 3), so that a
    # time shift of T/6 maps element j of copy c onto element j of copy c + 1 (iron-loss time series, coreloss.py)
    nW = int(round(S / (np.pi / 3 / p)))                 # wedges per pole pair (6)
    W = S / nW
    ps = PSLG(h_r)
    for sk in (st, co):
        for e in sk["edges"]:
            if e["type"] == "line":                      # sector boundary lines of the JSON: replaced below
                a1_, a2_ = np.angle(complex(*e["p1"])), np.angle(complex(*e["p2"]))
                if abs(a1_ - a2_) < 1e-9 and min(abs(a1_), abs(a1_ - pole)) < 1e-9:
                    continue
            for seg in _clip_wedge(_edge_pts(e, h_r, sag), 0.0, W):
                ps.add(seg, refine=e["type"] == "line")
    ps.add(r2 * np.exp(1j * np.linspace(0, W, Nb // nW + 1)), refine=False)
    for a in (0.0, W):
        ps.add(np.array([r2, Rsi]) * np.exp(1j * a), refine=True)
        ps.add(np.array([Rsi, Rso]) * np.exp(1j * a), refine=True)
    Vw, Tw = ps.mesh(q=q, max_area=None)
    zw = Vw @ np.array([1, 1j])
    allz = np.concatenate([zw * np.exp(1j * k * W) for k in range(nW)])
    from scipy.spatial import cKDTree
    xy = np.c_[allz.real, allz.imag]
    pairs = cKDTree(xy).query_pairs(1e-9)
    parent = np.arange(len(xy))
    for a_, b_ in pairs:
        ra, rb = parent[a_], parent[b_]
        while parent[ra] != ra: ra = parent[ra]
        while parent[rb] != rb: rb = parent[rb]
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    for i_ in range(len(parent)):
        r_ = parent[i_]
        while parent[r_] != r_: r_ = parent[r_]
        parent[i_] = r_
    uniq, inv = np.unique(parent, return_inverse=True)
    V = xy[uniq]
    T = np.concatenate([inv[Tw + k * len(Vw)] for k in range(nW)])
    nodes_s = V
    zc = (V[T].mean(1) @ np.array([1, 1j]))
    mat = np.zeros(len(T), int)
    cond = -np.ones(len(T), int)
    core = [r for r in st["regions"] if r["kind"] == "core"]
    coil_wind = []
    k_coil = 0
    tu = turns
    for ip, rot in enumerate(rots):
        for reg in core:
            mat[_inside(_region_poly(st, reg, rot), zc)] = 1
        for reg in co["regions"]:
            poly = _region_poly(co, reg, rot)
            ins = _inside(poly, zc)
            mat[ins] = 0
            cond[ins] = k_coil
            w = np.zeros(3)
            w["UVW".index(reg["phase"])] = reg["sign"] * (tu if tu is not None else reg["turns"]) * (-1) ** ip
            coil_wind.append(w)
            k_coil += 1
    mat[np.abs(zc) > Rso] = 0
    band, on0, onS, r = _boundary_sets(V, S, r2, Nb)
    dir_s = np.where(np.abs(r - Rso) < 1e-9)[0]
    stator = PartMesh(nodes=V, tris=T, mat=mat, cond=cond, band_nodes=band, dirichlet=dir_s,
                      per_master=on0, per_slave=onS)
    stator.wedge = (len(Tw), nW, W)
    stator.finish(k_coil)
    coil_wind = np.array(coil_wind)

    # ---------------- rotor ----------------
    pr = PSLG(h_r)
    n_o = int(np.ceil(S * Rr / (0.8 * h_gap)))
    pr.add(Rri * np.exp(1j * np.linspace(0, S, int(np.ceil(S * Rri / h_rotor)) + 1)), refine=True)
    pr.add(Rr * np.exp(1j * np.linspace(0, S, n_o + 1)), refine=True)
    pr.add(r1 * np.exp(1j * np.linspace(0, S, Nb + 1)), refine=False)
    pr.add(np.array([Rri, Rr, r1]), refine=True)
    pr.add(np.array([Rri, Rr, r1]) * np.exp(1j * S), refine=True)
    polys = []
    for k in range(2):
        rot = np.exp(1j * (d0 + k * pole))
        for kind, poly, ang in pockets:
            P = np.asarray(poly, complex) * MM * rot
            pr.add(P, closed=True, refine=True)
            polys.append((k, kind, P, ang))
    V, T = pr.mesh(q=q, max_area=h_rotor ** 2 / 2)
    zc = (V[T].mean(1) @ np.array([1, 1j]))
    rr = np.abs(zc)
    mat = np.where(rr < Rr, 1, 0)
    Brvec = np.zeros((len(T), 2))
    mid = -np.ones(len(T), int)
    im = 0
    for k, kind, P, ang in polys:
        ins = _inside(P, zc)
        if kind == "void":
            mat[ins] = 0
        else:
            mat[ins] = 2
            a = ang + d0 + k * pole
            Brvec[ins] = (-1) ** k * Br * np.array([np.cos(a), np.sin(a)])
            mid[ins] = im
            im += 1
    band, on0, onS, r = _boundary_sets(V, S, r1, Nb)
    dir_r = np.where(np.abs(r - Rri) < 1e-9)[0]
    rotor = PartMesh(nodes=V, tris=T, mat=mat, cond=-np.ones(len(T), int), band_nodes=band, dirichlet=dir_r,
                     per_master=on0, per_slave=onS, Brvec=Brvec, magnet_id=mid)
    rotor.finish(0)

    # U-phase axis (electrical): angle of the fundamental MMF phasor of phase U
    ang_c = np.array([np.angle(np.mean(stator.nodes[stator.tris[stator.cond == c]].mean(1) @ np.array([1, 1j])))
                      for c in range(k_coil)])
    phasor = (coil_wind * np.exp(1j * p * ang_c)[:, None]).sum(0)
    theta_U = float(np.angle(phasor[0])) - np.pi / 2        # flux axis = conductor-density phasor - 90 deg
    geo = SectorGeometry(p=p, S=S, Nb=Nb, r1=r1, r2=r2, L=L, stator=stator, rotor=rotor, coil_wind=coil_wind,
                         Npcp=Npcp or m["Npcp"], d0=d0, theta_U=theta_U)
    geo.info = dict(n_nodes=len(stator.nodes) + len(rotor.nodes), phase_angles_deg=np.degrees(np.angle(phasor)) - 90,
                    magnet_area_mm2=float(rotor.area[rotor.mat == 2].sum() / MM ** 2 / 2),
                    Rr=Rr, g=g, Zs=Zs)
    if verbose:
        print(f"[mesh] stator {len(stator.nodes)} nodes, rotor {len(rotor.nodes)} nodes, band {Nb}; "
              f"phase axes {np.round(geo.info['phase_angles_deg'], 1)} deg el; magnets/pole "
              f"{geo.info['magnet_area_mm2']:.1f} mm2")
    return geo


def pockets_from_json(geom_json, n_arc=16):
    """rotor pockets of pole 0 of a jmag/kth_design geometry JSON, in the pole frame (d-axis on +x, mm)"""
    G = json.load(open(geom_json)) if isinstance(geom_json, str) else geom_json
    d0 = G["alignment"]["d_axis_pole0_deg"]
    rot = np.exp(-1j * np.radians(d0))
    R = [s for s in G["sketches"] if s["name"] == "Rotor"][0]
    out = []
    for reg in R["regions"]:
        if reg["kind"] == "core":
            continue
        P = _region_poly(R, reg, rot, n_arc=n_arc) / MM
        if abs(P[0] - P[-1]) < 1e-9:
            P = P[:-1]
        if reg["kind"] == "magnet":
            out.append(("magnet", P, np.radians(reg["mag_angle_deg"] - d0)))
        else:
            out.append(("void", P, None))
    return out


# ---------------------------------------------------------------------------------------------
V0_TOOTH = 2 * 2.128614          # V0 tooth width [mm] (parallel teeth)
V0_X_TOP, V0_X_BOT = 83.95536, 96.239396     # slot body (coil) start / slot bottom, in the tooth frame [mm]


def stator_variant(geom_json, w_t=V0_TOOTH, d_s=0.0):
    """Copy of the V0 geometry JSON with the stator slots changed: parallel teeth of width w_t, slot bottom moved
    outwards by d_s (slot body deeper, yoke thinner), coil layers split at the middle of the slot body as in V0.
    Tooth tips, slot opening, bore, outer diameter and winding unchanged. Works in the frame of the nearest tooth."""
    import copy
    G = copy.deepcopy(json.load(open(geom_json)) if isinstance(geom_json, str) else geom_json)
    Zs = G["machine"]["Zs"]
    tp = 2 * np.pi / Zs
    x_b = V0_X_BOT + d_s
    x_m = 0.5 * (V0_X_TOP + x_b)
    y0 = V0_TOOTH / 2

    def tr(p):
        z = complex(*p)
        k = round(np.angle(z) / tp)
        w = z * np.exp(-1j * k * tp)
        x, y = w.real, w.imag
        if abs(abs(y) - y0) < 2e-3:
            y = np.sign(y) * w_t / 2
            if abs(x - V0_X_BOT) < 2e-3:
                x = x_b
            elif abs(x - 0.5 * (V0_X_TOP + V0_X_BOT)) < 2e-3:
                x = x_m
        w = complex(x, y) * np.exp(1j * k * tp)
        return [float(w.real), float(w.imag)]

    for s in G["sketches"]:
        if s["name"] in ("Stator", "Coil"):
            for e in s["edges"]:
                e["p1"], e["p2"] = tr(e["p1"]), tr(e["p2"])
            for r in s["regions"]:
                r.pop("area_mm2", None)
    G["machine"]["stator_variant"] = dict(w_t=w_t, d_s=d_s, yoke_mm=G["machine"]["stator_Rext"] - np.hypot(x_b, w_t / 2))
    return G


def coil_areas(G):
    """areas [mm2] of the coil regions (layer 1, layer 2) of slot 1, and the mean coil-side radius [mm]"""
    co = [s for s in G["sketches"] if s["name"] == "Coil"][0]
    out = {}
    for r in co["regions"]:
        if r.get("slot") == 1:
            P = _region_poly(co, r) / MM
            out[r["layer"]] = (0.5 * abs(np.sum(P.real * np.roll(P.imag, -1) - np.roll(P.real, -1) * P.imag)),
                               float(np.mean(np.abs(P))))
    return out
