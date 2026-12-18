# -*- coding: utf-8 -*-
"""Fillets for topology-free pocket layouts (D5.5, 2026-12-10).

The pyleecan families (topo.families) have sharp pocket corners. In the centrifugal stress FE (opt.stress) a sharp
re-entrant iron corner is a stress singularity: the peak von Mises grows with mesh refinement and says little about
the real rotor. The shape-optimised rotors (opt.rotor_param, v2A / v2B) have fillets r_c 1.0, r_E 2.0, r_A 2.2 mm.

fillet_pockets rounds every free convex corner of every void pocket (a corner of the air pocket = a re-entrant
corner of the iron). A corner is free when no other pocket of the same connected group touches it (magnet / void
junctions are kept, so magnets stay rectangular blocks). Rounding only removes air, so bridges, webs and the hub
distance can only grow. Magnet corners that touch iron directly cannot be rounded; they are counted.
"""
from __future__ import annotations

import numpy as np

from opt.rotor_param import fillet_arc
from topo.core import groups


def _signed_area(z):
    return 0.5 * float(np.sum(z.real * np.roll(z.imag, -1) - np.roll(z.real, -1) * z.imag))


def _simplify(z, tol=1e-6):
    """drop repeated points and collinear points"""
    z = np.asarray(z, complex)
    keep = np.abs(z - np.roll(z, 1)) > tol
    z = z[keep]
    a, b = np.roll(z, 1) - z, np.roll(z, -1) - z
    col = np.abs(a.real * b.imag - a.imag * b.real) < tol * (np.abs(a) * np.abs(b) + 1e-12)
    return z[~col]


def _rdp_closed(z, eps):
    """Ramer-Douglas-Peucker on a closed polygon (tiny arcs of nearly sharp corners collapse to one corner)"""
    def rdp(P):
        if len(P) < 3:
            return P
        a, b = P[0], P[-1]
        d = b - a
        L = abs(d)
        dist = np.abs(((P - a) * np.conj(d)).imag) / L if L > 1e-12 else np.abs(P - a)
        k = int(np.argmax(dist))
        if dist[k] > eps:
            return np.r_[rdp(P[:k + 1])[:-1], rdp(P[k:])]
        return np.array([a, b])
    k = int(np.argmax(np.abs(z - z[0])))                      # split at the farthest point from z[0]
    A = rdp(np.r_[z[:k + 1]])
    B = rdp(np.r_[z[k:], z[:1]])
    return np.r_[A[:-1], B[:-1]]


def _rdp_keep(z, eps, keep):
    """closed-polygon RDP that never drops a point with keep True (points shared with a neighbouring pocket stay,
    so no iron sliver opens between a void and its magnet); without kept points: plain _rdp_closed"""
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return _rdp_closed(z, eps), np.zeros(0, bool)
    n = len(z)
    out, kout = [], []
    for a, b in zip(idx, np.r_[idx[1:], idx[0] + n]):
        seg = np.array([z[k % n] for k in range(a, b + 1)])
        r = _rdp_open(seg, eps)
        out.append(r[:-1])
        kout.append(np.r_[True, np.zeros(len(r) - 2, bool)])
    return np.concatenate(out), np.concatenate(kout)


def _rdp_open(P, eps):
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    d = b - a
    L = abs(d)
    dist = np.abs(((P - a) * np.conj(d)).imag) / L if L > 1e-12 else np.abs(P - a)
    k = int(np.argmax(dist))
    if dist[k] > eps:
        return np.r_[_rdp_open(P[:k + 1], eps)[:-1], _rdp_open(P[k:], eps)]
    return np.array([a, b])


def fillet_poly(z, r, free, max_angle=160.0, frac=0.45, npts=12):
    """round the convex corners z[i] (pocket interior angle < max_angle deg) with free[i] True.
    radius r, reduced so that each tangent length stays below frac x the shorter adjacent edge."""
    z = np.asarray(z, complex)
    n = len(z)
    s = np.sign(_signed_area(z))
    out = []
    for i in range(n):
        p0, p, p1 = z[i - 1], z[i], z[(i + 1) % n]
        a, b = p - p0, p1 - p
        convex = s * (a.real * b.imag - a.imag * b.real) > 0
        v1, v2 = p0 - p, p1 - p
        phi = np.degrees(np.arccos(np.clip((v1.real * v2.real + v1.imag * v2.imag) / (abs(v1) * abs(v2)), -1, 1)))
        if not (free[i] and convex and phi < max_angle and r > 0):
            out.append([p])
            continue
        lmin = min(abs(v1), abs(v2))
        t_max = frac * lmin
        rr = min(r, t_max * np.tan(np.radians(phi) / 2))
        if rr < 0.02:
            out.append([p])
            continue
        P = lambda c: np.array([c.real, c.imag])
        arc, _ = fillet_arc(P(p0), P(p), P(p1), rr, npts)
        out.append(list(arc[:, 0] + 1j * arc[:, 1]))
    return np.concatenate([np.asarray(o, complex) for o in out])


def fillet_pockets(pk, r=1.0, tol=0.05):
    """pocket list [(kind, z mm, angle)] -> filleted copy, info (number of rounded corners, sharp magnet corners)"""
    from scipy.spatial import cKDTree
    G, D = groups(pk, tol)
    owner = {i: gi for gi, g in enumerate(G) for i in g}
    trees = [cKDTree(np.c_[d.real, d.imag]) for d in D]
    out, n_round, n_sharp_mag = [], 0, 0
    for i, (kind, z, ang) in enumerate(pk):
        others = [j for j in G[owner[i]] if j != i]

        def free_of(zz):
            f = np.ones(len(zz), bool)
            for j in others:
                f &= trees[j].query(np.c_[zz.real, zz.imag])[0] > tol
            return f
        if kind == "magnet":                                     # magnets unchanged; count corners on the iron
            zs = _rdp_closed(_simplify(z), 0.03)
            n_sharp_mag += int(free_of(zs).sum())
            out.append((kind, z, ang))
            continue
        z = _simplify(z)
        z, _ = _rdp_keep(z, 0.03, ~free_of(z))
        free = free_of(z)
        zf = fillet_poly(z, r, free)
        n_round += int(len(zf) != len(z))
        out.append((kind, zf, ang))
    return out, dict(n_rounded_pockets=n_round, sharp_magnet_corners=n_sharp_mag)
