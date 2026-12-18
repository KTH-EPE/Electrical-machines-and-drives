# -*- coding: utf-8 -*-
"""
Three-tier MEC, tiers 1 and 3 (prototype, 2026-12-07):

tier 1  region graph from the rotor image + the stator description
        rotor: full-machine raster of the rotor (0.1 mm); thick iron = morphological opening of the iron with a disk of
        diameter w_neck; necks (bridges, posts) = iron - thick; thick components = iron regions (one node each);
        magnets (MMF + permeance between the regions on their two sides), air barriers (leakage permeance between the
        regions around them), rotor surface bins (region per angle) for the air gap. Anti-periodicity: the regions of
        one pole are the nodes; regions of the neighbouring poles map onto them with sign (-1)^k; a region spanning all
        poles (rotor core) is split into angular sectors over one pole (anti-periodic links).
        stator: from the stator description, not from an image (fixed topology): per tooth a tip node and a root node,
        tooth body (saturable), yoke segment per slot (saturable, carries the slot MMF), slot leakage between tooth
        tips; winding from the conductor matrix [layer, slot, phase] (any layers / pitch / distribution) and the
        periodicity of the model (one pole, anti-periodic: integer slots per pole; other windows to be added).
tier 3  lumped nodal MEC (magnetic scalar potential): air gap per rotor-surface bin and tooth (tooth arc 1/g, slot
        opening with circular fringing), Newton on the node potentials; flux linkage from the tooth fluxes through the
        winding function; psi_d, psi_q, T_dq over rotor positions as the meshed MEC; per-class calibration factors
        (gap, bridge, leakage, slot leakage, tooth, magnet) fitted on a few meshed-MEC operating points (tier 2).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

MU0 = 4e-7 * np.pi


# ============================================================================ B(H) of a steel
class BofH:
    """B(H) of a steel curve: monotone PCHIP in H (smooth derivative for Newton), air line beyond the table"""

    def __init__(self, curve):
        from scipy.interpolate import PchipInterpolator
        H, B = np.asarray(curve.H_tab, float), np.asarray(curve.B_tab, float)
        keep = np.r_[True, np.diff(H) > 0]
        self.H, self.B = H[keep], B[keep]
        self.f = PchipInterpolator(self.H, self.B, extrapolate=False)
        self.df = self.f.derivative()
        self.Hm, self.Bm = self.H[-1], self.B[-1]

    def __call__(self, H):
        a = np.abs(np.asarray(H, float))
        hi = a > self.Hm
        Bv = np.where(hi, self.Bm + MU0 * (a - self.Hm), self.f(np.minimum(a, self.Hm)))
        dB = np.where(hi, MU0, self.df(np.minimum(a, self.Hm)))
        return np.sign(H) * Bv, np.maximum(dB, MU0)


# ============================================================================ tier 1
@dataclass
class Graph:
    nodes: list = field(default_factory=list)            # names
    fixed: dict = field(default_factory=dict)            # node -> fixed potential (none by default)
    edges: list = field(default_factory=list)            # dicts: i, si, j, sj, kind, params
    bins: dict = field(default_factory=dict)             # rotor surface: theta [rad] (pole frame), node, sign, dth
    info: dict = field(default_factory=dict)

    def node(self, name):
        if name not in self.nodes:
            self.nodes.append(name)
        return self.nodes.index(name)


def segment_iron(iron, h, alpha=0.6, min_peak=0.2e-3, verbose=False):
    """regions and necks of the iron by watershed on the distance transform with saddle-ratio merging.
    Basins of the distance-transform maxima; adjacent basins are merged (greedily, largest ratio first) while the saddle
    radius of their common boundary is > alpha x the smaller of their peak radii (same body). The remaining boundaries
    are necks (bridges, posts) of any width: width = 2 x saddle radius, length = skeleton length through the saddle
    where the local width is <= 1.3 x the neck width. Returns reg (region label per pixel, 0 = not iron) and the necks
    (dicts a, b, w, l, pa, pb: pixel (row, col) on each side of the saddle)."""
    import heapq
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    edt = ndimage.distance_transform_edt(iron) * h
    comp, _ = ndimage.label(iron)
    pk = peak_local_max(edt, min_distance=max(1, int(round(0.3e-3 / h))), threshold_abs=min_peak, labels=comp,
                        exclude_border=False)
    mk = np.zeros(iron.shape, int)
    mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    ws = watershed(-edt, mk, mask=iron)
    nb = int(ws.max())
    peak = np.zeros(nb + 1)
    np.maximum.at(peak, ws[iron], edt[iron])
    nr, nc = iron.shape
    flat = np.arange(nr * nc).reshape(nr, nc)
    nbr = {i: {} for i in range(1, nb + 1)}                      # root -> {root: (saddle, pixel a, pixel b)}
    for A, B, EA, EB, FA, FB in ((ws[:, :-1], ws[:, 1:], edt[:, :-1], edt[:, 1:], flat[:, :-1], flat[:, 1:]),
                                 (ws[:-1, :], ws[1:, :], edt[:-1, :], edt[1:, :], flat[:-1, :], flat[1:, :])):
        m = (A > 0) & (B > 0) & (A != B)
        a_, b_, v = A[m], B[m], np.minimum(EA[m], EB[m])
        fa, fb = FA[m], FB[m]
        key = np.minimum(a_, b_).astype(np.int64) * (nb + 1) + np.maximum(a_, b_)
        o = np.lexsort((-v, key))                                   # per key: largest saddle first
        key, v, a_, b_, fa, fb = key[o], v[o], a_[o], b_[o], fa[o], fb[o]
        first = np.r_[True, key[1:] != key[:-1]]
        for k_, s_, x, y, px, py in zip(key[first], v[first], a_[first], b_[first], fa[first], fb[first]):
            x, y = int(x), int(y)
            if s_ > nbr[x].get(y, (-1,))[0]:
                nbr[x][y] = (float(s_), int(px), int(py))
                nbr[y][x] = (float(s_), int(py), int(px))
    par = list(range(nb + 1))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    pk_r = peak.copy()
    heap = [(-t[0] / min(pk_r[a], pk_r[b]), a, b) for a in nbr for b, t in nbr[a].items() if a < b]
    heapq.heapify(heap)
    while heap:
        r_, a, b = heapq.heappop(heap)
        ra, rb = find(a), find(b)
        if ra == rb or rb not in nbr[ra]:
            continue
        cur = nbr[ra][rb][0] / min(pk_r[ra], pk_r[rb])
        if abs(cur + r_) > 1e-12:                                 # stale entry
            heapq.heappush(heap, (-cur, ra, rb))
            continue
        if cur <= alpha:
            break
        if len(nbr[ra]) < len(nbr[rb]):
            ra, rb = rb, ra
        par[rb] = ra
        pk_r[ra] = max(pk_r[ra], pk_r[rb])
        for c, t in nbr.pop(rb).items():
            if c == ra:
                continue
            nbr[c].pop(rb, None)
            if t[0] > nbr[ra].get(c, (-1,))[0]:
                nbr[ra][c] = t
                nbr[c][ra] = (t[0], t[2], t[1])
            heapq.heappush(heap, (-nbr[ra][c][0] / min(pk_r[ra], pk_r[c]), ra, c))
        nbr[ra].pop(rb, None)
    roots = np.array([find(i) for i in range(nb + 1)])
    reg = roots[ws]
    reg[~iron] = 0
    from skimage.morphology import skeletonize
    sk = skeletonize(iron)
    # necks = connected pieces of each remaining region boundary (one pair of regions can touch at several necks)
    necks = []
    pairs = {}
    for A, B, EA, EB, FA, FB in ((reg[:, :-1], reg[:, 1:], edt[:, :-1], edt[:, 1:], flat[:, :-1], flat[:, 1:]),
                                 (reg[:-1, :], reg[1:, :], edt[:-1, :], edt[1:, :], flat[:-1, :], flat[1:, :])):
        m = (A > 0) & (B > 0) & (A != B)
        sw = A[m] > B[m]
        a_, b_ = np.where(sw, B[m], A[m]), np.where(sw, A[m], B[m])
        fa, fb = np.where(sw, FB[m], FA[m]), np.where(sw, FA[m], FB[m])
        v = np.minimum(EA[m], EB[m])
        for x, y, u, w_, vv in zip(a_, b_, fa, fb, v):
            pairs.setdefault((int(x), int(y)), []).append((int(u), int(w_), float(vv)))
    from skimage.morphology import skeletonize
    sk = skeletonize(iron)
    for (a, b), lst in pairs.items():
        arr = np.array(lst)
        img = np.zeros(iron.shape, bool)
        img.flat[arr[:, 0].astype(int)] = True
        cl, ncl = ndimage.label(ndimage.binary_dilation(img, iterations=1), structure=np.ones((3, 3)))
        cid = cl.flat[arr[:, 0].astype(int)]
        for c in range(1, ncl + 1):
            sel = arr[cid == c]
            if len(sel) == 0:
                continue
            k = int(np.argmax(sel[:, 2]))
            s_, pa, pb = float(sel[k, 2]), int(sel[k, 0]), int(sel[k, 1])
            if s_ < 0.5 * h:
                continue
            w = 2 * s_
            cand = sk & (edt <= 0.65 * w + h) & ((reg == a) | (reg == b))
            ra_, ca_ = divmod(pa, nc)
            win = 4 + int(w / h)
            r0, r1, c0, c1 = max(ra_ - win, 0), ra_ + win + 1, max(ca_ - win, 0), ca_ + win + 1
            lab_c, _ = ndimage.label(cand[max(ra_ - 200, 0):ra_ + 201, max(ca_ - 200, 0):ca_ + 201], structure=np.ones((3, 3)))
            oy, ox = max(ra_ - 200, 0), max(ca_ - 200, 0)
            ids = np.unique(lab_c[r0 - oy:r1 - oy, c0 - ox:c1 - ox])
            ids = ids[ids > 0]
            l = max(1.1 * h * np.isin(lab_c, ids).sum(), w) if len(ids) else w
            necks.append(dict(a=int(a), b=int(b), w=w, l=l, pa=divmod(pa, nc), pb=divmod(pb, nc),
                              peaks=(float(pk_r[a]), float(pk_r[b]))))
    if verbose:
        ws_ = [n["w"] for n in necks] or [0]
        print(f"  segmentation: {nb} basins -> {len(np.unique(reg)) - 1} regions, {len(necks)} necks "
              f"(width {min(ws_) * 1e3:.2f}-{max(ws_) * 1e3:.2f} mm)")
    return reg, necks


def rotor_graph(M, h=0.1e-3, w_neck=4.0e-3, n_bins=360, sector_len=5e-3, verbose=False, seg="watershed", alpha=0.6,
                n_core_sectors=9, n_core_layers=3, n_across=2):
    """tier 1 for the rotor of a JsonPMSM-like machine M (holes, R_ri, R_ro, tau, p, Br, mur_pm)"""
    t0 = time.time()
    R = M.R_ro
    n = int(np.ceil(2 * R / h)) + 2
    x = (np.arange(n) - n / 2 + 0.5) * h
    X, Y = np.meshgrid(x, x)
    RS, TH = np.hypot(X, Y), np.mod(np.arctan2(Y, X), 2 * np.pi)
    k_pole = np.floor(TH / M.tau).astype(int)
    TL = TH - k_pole * M.tau                                       # angle within its pole
    code, br_r, br_t, _ = M.classify(TL, RS)                       # classify works in the pole frame
    rot = (RS >= M.R_ri) & (RS < M.R_ro)
    iron = (code == 1) & rot
    mag = (code == 2) & rot
    air = (code == 0) & rot
    ws_necks = None
    if seg == "watershed":                                         # necks of any width (saddle-ratio criterion)
        reg, ws_necks = segment_iron(iron, h, alpha=alpha, verbose=verbose)
        _, inv = np.unique(reg, return_inverse=True)
        lab = inv.reshape(reg.shape)                               # 0 = not iron, regions 1..nlab
        nlab = int(lab.max())
        for nk in ws_necks:
            nk["la"], nk["lb"] = int(lab[nk["pa"]]), int(lab[nk["pb"]])
        thick = lab > 0
        neck = np.zeros_like(thick)
        # neck zones (around each saddle): excluded from the air-pocket leakage rings so that the iron of a bridge is
        # not counted again as an air leakage path between the two regions it joins
        nz = np.zeros(thick.shape, bool)
        for nk in ws_necks:
            rr_ = int(np.ceil((max(nk["l"] / 2, nk["w"]) + 0.3e-3) / h))
            (i0, j0) = nk["pa"]
            sl = (slice(max(i0 - rr_, 0), min(i0 + rr_ + 1, nz.shape[0])), slice(max(j0 - rr_, 0), min(j0 + rr_ + 1, nz.shape[1])))
            yy, xx = np.ogrid[sl[0], sl[1]]
            nz[sl] |= (yy - i0) ** 2 + (xx - j0) ** 2 <= rr_ * rr_
    else:                                                          # morphological opening with a disk of w_neck
        nz = None
        rad = int(round(w_neck / 2 / h))
        disk = (np.add.outer(np.arange(-rad, rad + 1) ** 2, np.arange(-rad, rad + 1) ** 2) <= rad * rad)
        thick = ndimage.binary_opening(iron, structure=disk)
        neck = iron & ~thick
        lab, nlab = ndimage.label(thick)
    edt = ndimage.distance_transform_edt(iron) * h
    nlab_n, nn = ndimage.label(neck, structure=np.ones((3, 3)))
    G = Graph()
    # --- regions: centroid angle -> pole index; representative = pole 0 window [-eps, tau - eps)
    idx = np.arange(1, nlab + 1)
    cy = ndimage.mean(Y, lab, idx)
    cx = ndimage.mean(X, lab, idx)
    area = ndimage.sum(np.ones_like(X), lab, idx) * h * h
    rc = np.hypot(cx, cy)
    tc = np.mod(np.arctan2(cy, cx) + 0.01, 2 * np.pi) - 0.01
    rep = {}                                                       # label -> (node, sign)
    core = []
    win = {}
    for L, r_, t_ in zip(idx, rc, tc):
        if r_ < M.R_ri:                                           # spans all poles
            core.append(L)
            continue
        k = int(np.floor((t_ + 0.01) / M.tau))
        if k == 0:
            win[L] = (r_, t_)
    # --- window regions -> sectors along their geodesic length (saturable tangential links between sectors)
    from skimage.graph import MCP_Geometric
    NODE = np.full(lab.shape, -1, int)
    SIGN = np.zeros(lab.shape)
    # rotor core (one region spanning all poles): angular sectors over one pole, nodes C.k with the pole sign (-1)^k_pole,
    # tangential saturable links, anti-periodic closure; q-axis flux crosses the core in series (not a single node at 0)
    K_c = max(3, int(round(n_core_sectors)))
    K_r = max(1, int(round(n_core_layers)))
    for L in core:
        mL = lab == L
        kk = np.minimum((TL[mL] / M.tau * K_c).astype(int), K_c - 1)
        # radial layers by radius quantiles of the core pixels (equal area): the q-axis flux can choose its depth
        rq = np.quantile(RS[mL], np.linspace(0, 1, K_r + 1))
        rq[0], rq[-1] = M.R_ri, M.R_ro
        ll = np.clip(np.searchsorted(rq, RS[mL], side="right") - 1, 0, K_r - 1)
        ids = np.array([[G.node(f"C.{q}" if K_r == 1 else f"C.{q}.{m}") for m in range(K_r)] for q in range(K_c)])
        NODE[mL] = ids[kk, ll]
        SIGN[mL] = (-1.0) ** k_pole[mL]
        rr_line = np.arange(M.R_ri, M.R_ro, h / 2)
        for q in range(K_c):
            # tangential links per layer across the sector boundary (anti-periodic closure after the last sector)
            ang = (q + 1) * M.tau / K_c
            xs, ys = rr_line * np.cos(ang), rr_line * np.sin(ang)
            ii_ = np.clip(np.round(ys / h + n / 2 - 0.5).astype(int), 0, n - 1)
            jj_ = np.clip(np.round(xs / h + n / 2 - 0.5).astype(int), 0, n - 1)
            on = lab[ii_, jj_] == L
            qn, sn = (q + 1, 1.0) if q + 1 < K_c else (0, -1.0)
            for m in range(K_r):
                onm = on & (rr_line >= rq[m]) & (rr_line < rq[m + 1])
                if not onm.any():
                    continue
                t_b = max(onm.sum() * h / 2, h)
                r_mid = float(np.mean(rr_line[onm]))
                G.edges.append(dict(i=int(ids[q, m]), si=1.0, j=int(ids[qn, m]), sj=sn, kind="rotor", A=t_b * M.la,
                                    l=r_mid * M.tau / K_c, core=True))
            # radial links between adjacent layers inside the sector (arc of core iron at the layer interface)
            a0, a1 = q * M.tau / K_c, (q + 1) * M.tau / K_c
            for m in range(K_r - 1):
                ri = rq[m + 1]
                th_ = np.linspace(a0, a1, 64)
                xs, ys = ri * np.cos(th_), ri * np.sin(th_)
                ii_ = np.clip(np.round(ys / h + n / 2 - 0.5).astype(int), 0, n - 1)
                jj_ = np.clip(np.round(xs / h + n / 2 - 0.5).astype(int), 0, n - 1)
                frac = float(np.mean(lab[ii_, jj_] == L))
                if frac <= 0:
                    continue
                arc = frac * ri * (a1 - a0)
                rm0 = 0.5 * (rq[m] + rq[m + 1]); rm1 = 0.5 * (rq[m + 1] + rq[m + 2])
                G.edges.append(dict(i=int(ids[q, m]), si=1.0, j=int(ids[q, m + 1]), sj=1.0, kind="rotor",
                                    A=arc * M.la, l=max(rm1 - rm0, h), core=True))
    G.info["regions"] = {}
    for L in win:
        rr, cc = np.nonzero(lab == L)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        sub = lab[r0:r1, c0:c1] == L
        cy_, cx_ = rr.mean() - r0, cc.mean() - c0
        far = np.argmax((rr - r0 - cy_) ** 2 + (cc - c0 - cx_) ** 2)
        cost = np.where(sub, 1.0, np.inf)
        dA, _ = MCP_Geometric(cost).find_costs([(rr[far] - r0, cc[far] - c0)])
        dA = np.where(sub, dA, np.nan)
        eB = np.unravel_index(np.nanargmax(dA), dA.shape)             # other end of the region (geodesically farthest)
        dB, _ = MCP_Geometric(cost).find_costs([eB])
        dB = np.where(sub, dB, np.nan)
        glen = float(np.nanmax(dA)) * h
        K = int(np.clip(round(glen / sector_len), 1, 10))
        sgeo = dA / np.maximum(dA + dB, 1e-9)                         # 0 .. 1 from end A to end B (mirror symmetric)
        k_of = np.minimum((np.nan_to_num(sgeo) * K).astype(int), K - 1)
        seg = glen / K
        widths = []
        RSs = RS[r0:r1, c0:c1]
        if n_across >= 2:
            # each sector split across its width (inner / outer half by radius): flux crossing a pole piece from one
            # barrier face to the other meets a saturable link (cross-saturation by the d-axis / magnet flux)
            ids_h = [[G.node(f"R{L}.{k}.i"), G.node(f"R{L}.{k}.o")] for k in range(K)]
            for k in range(K):
                mk = sub & (k_of == k)
                med = float(np.median(RSs[mk])) if mk.any() else 0.0
                mi, mo = mk & (RSs < med), mk & (RSs >= med)
                if not mi.any():
                    mi, mo = mo, mo
                NODE[r0:r1, c0:c1][mi], SIGN[r0:r1, c0:c1][mi] = ids_h[k][0], 1.0
                NODE[r0:r1, c0:c1][mo], SIGN[r0:r1, c0:c1][mo] = ids_h[k][1], 1.0
                w_k = mk.sum() * h * h / seg
                widths.append(w_k)
                if mi.any() and mo.any() and ids_h[k][0] != ids_h[k][1]:
                    yi, xi = np.nonzero(mi); yo, xo = np.nonzero(mo)
                    dcen = h * float(np.hypot(yi.mean() - yo.mean(), xi.mean() - xo.mean()))
                    G.edges.append(dict(i=ids_h[k][0], si=1.0, j=ids_h[k][1], sj=1.0, kind="rotor",
                                        A=seg * M.la, l=max(dcen, h)))
            for k in range(K - 1):
                for s_ in (0, 1):
                    G.edges.append(dict(i=ids_h[k][s_], si=1.0, j=ids_h[k + 1][s_], sj=1.0, kind="rotor",
                                        A=0.25 * (widths[k] + widths[k + 1]) * M.la, l=seg))
        else:
            ids = [G.node(f"R{L}.{k}") for k in range(K)]
            for k in range(K):
                mk = sub & (k_of == k)
                NODE[r0:r1, c0:c1][mk], SIGN[r0:r1, c0:c1][mk] = ids[k], 1.0
                widths.append(mk.sum() * h * h / seg)
            for k in range(K - 1):
                G.edges.append(dict(i=ids[k], si=1.0, j=ids[k + 1], sj=1.0, kind="rotor",
                                    A=0.5 * (widths[k] + widths[k + 1]) * M.la, l=seg))
        G.info["regions"][f"R{L}"] = dict(r=float(win[L][0]), theta=float(win[L][1]), area_mm2=float(area[L - 1] * 1e6),
                                          length_mm=glen * 1e3, sectors=K, width_mm=[round(w * 1e3, 2) for w in widths])
    win_mask = (NODE >= 0) & ~np.isin(lab, core)
    _, (wi, wj) = ndimage.distance_transform_edt(~win_mask, return_indices=True)
    for L, r_, t_ in zip(idx, rc, tc):                             # regions of the other poles -> rotated lookup, sign
        if L in core or L in win:
            continue
        k = int(np.floor((t_ + 0.01) / M.tau))
        rr, cc = np.nonzero(lab == L)
        ang = -k * M.tau
        xr = X[rr, cc] * np.cos(ang) - Y[rr, cc] * np.sin(ang)
        yr = X[rr, cc] * np.sin(ang) + Y[rr, cc] * np.cos(ang)
        ii = np.clip(np.round(yr / h + n / 2 - 0.5).astype(int), 0, n - 1)
        jj = np.clip(np.round(xr / h + n / 2 - 0.5).astype(int), 0, n - 1)
        NODE[rr, cc] = NODE[wi[ii, jj], wj[ii, jj]]
        SIGN[rr, cc] = (-1.0) ** k
    _, (ni_, nj_) = ndimage.distance_transform_edt(NODE < 0, return_indices=True)
    node_at = lambda i, j: (int(NODE[ni_[i, j], nj_[i, j]]), float(SIGN[ni_[i, j], nj_[i, j]]))

    def groups(mask, minpix=3):
        """(node, sign) groups of the thick pixels in mask, with pixel counts"""
        ii, jj = np.nonzero(mask & (NODE >= 0))
        keys = list(zip(NODE[ii, jj], SIGN[ii, jj]))
        u, cnt = np.unique(np.array(keys), axis=0, return_counts=True) if keys else (np.zeros((0, 2)), [])
        return [((int(a), float(b)), c) for (a, b), c in zip(u, cnt) if c >= minpix], (ii, jj, keys)
    grow = lambda m, k=2: ndimage.binary_dilation(m, iterations=k)
    in_win = lambda mask: (lambda t: (t >= -0.01) & (t < M.tau - 0.01))(
        np.mod(np.arctan2(Y[mask].mean(), X[mask].mean()) + 0.01, 2 * np.pi) - 0.01)
    # --- necks from the watershed: one bridge edge per region boundary (node of the sector next to the saddle)
    _, nearest_air = ndimage.distance_transform_edt(iron, return_indices=True)
    for nk in (ws_necks or []):
        (ia, ja), (ib, jb) = nk["pa"], nk["pb"]
        t_ = np.mod(np.arctan2(Y[ia, ja], X[ia, ja]) + 0.01, 2 * np.pi) - 0.01
        if not (-0.01 <= t_ < M.tau - 0.01):
            continue
        (ni, si), (nj, sj) = node_at(ia, ja), node_at(ib, jb)
        if (ni == nj and si == sj) or ni < 0 or nj < 0:
            continue
        # cut across the neck through the saddle, air to air (flux = la x difference of A at its ends)
        q1 = np.array([nearest_air[0][ia, ja], nearest_air[1][ia, ja]], float)
        dvec = np.array([ia, ja], float) - q1
        dvec /= max(np.linalg.norm(dvec), 1e-9)
        q2 = np.array([ia, ja], float)
        for _ in range(int(4 * nk["w"] / h) + 8):
            q2 = q2 + 0.5 * dvec
            ii_, jj_ = int(round(q2[0])), int(round(q2[1]))
            if not iron[ii_, jj_]:
                break
        xy = lambda q: (float(X[int(round(q[0])), int(round(q[1]))]), float(Y[int(round(q[0])), int(round(q[1]))]))
        G.edges.append(dict(i=ni, si=si, j=nj, sj=sj, kind="bridge", w=nk["w"], l=nk["l"],
                            r=float(RS[ia, ja]), theta=float(np.mod(TH[ia, ja], 2 * np.pi)), cut=(xy(q1), xy(q2))))
    # --- necks (bridges, posts) of the opening segmentation
    for N in range(1, nn + 1):
        m = nlab_n == N
        if not in_win(m):
            continue
        gr, _ = groups(grow(m) & thick)
        if len(gr) < 2:
            continue
        # bottleneck width: largest w for which the two biggest adjacent node groups stay connected through neck
        # pixels with local half-width >= w / 2 (the narrowest section of the best path saturates first)
        gr = sorted(gr, key=lambda g: -g[1])[:2] if len(gr) > 2 else gr
        rr, cc = np.nonzero(grow(m, 3))
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        mc, ec = m[r0:r1, c0:c1], edt[r0:r1, c0:c1]
        ga = (NODE[r0:r1, c0:c1] == gr[0][0][0]) & (SIGN[r0:r1, c0:c1] == gr[0][0][1])
        gb = (NODE[r0:r1, c0:c1] == gr[1][0][0]) & (SIGN[r0:r1, c0:c1] == gr[1][0][1])
        lo, hi = h / 2, float(ec[mc].max()) + h
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            lb, _n = ndimage.label((mc & (ec >= mid)) | ga | gb, structure=np.ones((3, 3)))
            ok = len(np.intersect1d(np.unique(lb[ga]), np.unique(lb[gb]))) > 0
            lo, hi = (mid, hi) if ok else (lo, mid)
        w = max(2 * lo, 2 * h)
        sk = skeletonize(m)
        narrow = sk & (edt <= 0.75 * w)
        lng = max(narrow.sum() * h, w)                               # length of the narrow part
        (ni, si), (nj, sj) = gr[0][0], gr[1][0]
        if ni == nj and si == sj:
            continue
        G.edges.append(dict(i=ni, si=si, j=nj, sj=sj, kind="bridge", w=w, l=lng,
                            r=float(RS[m].mean()), theta=float(np.mod(TH[m].mean(), 2 * np.pi))))
    # --- magnets
    mlab, nm_ = ndimage.label(mag)
    for N in range(1, nm_ + 1):
        m = mlab == N
        if not in_win(m):
            continue
        bx = (br_r * np.cos(TH) - br_t * np.sin(TH))[m].mean()
        by = (br_r * np.sin(TH) + br_t * np.cos(TH))[m].mean()
        Br = np.hypot(bx, by)
        d = np.array([bx, by]) / Br
        px, py = X[m], Y[m]
        s_ = px * d[0] + py * d[1]
        t = np.percentile(s_, 99.5) - np.percentile(s_, 0.5)
        w = m.sum() * h * h / t
        c = np.array([px.mean(), py.mean()])
        side = []
        for sg in (-1, 1):
            hit = None
            for dd in np.arange(t / 2 + 0.3e-3, t / 2 + 8e-3, 0.2e-3):
                q = c + sg * dd * d
                ii, jj = int(round(q[1] / h + n / 2 - 0.5)), int(round(q[0] / h + n / 2 - 0.5))
                if lab[ii, jj] > 0:
                    hit = node_at(ii, jj)
                    break
            side.append(hit)
        if None in side:
            continue
        (ni, si), (nj, sj) = side
        tv = np.array([-d[1], d[0]])                                # across the magnet (perpendicular to Br)
        G.edges.append(dict(i=ni, si=si, j=nj, sj=sj, kind="magnet", t=t, w=w, Br=Br,
                            r=float(np.hypot(*c)), theta=float(np.mod(np.arctan2(c[1], c[0]), 2 * np.pi)),
                            cut=(tuple(c - 0.48 * w * tv), tuple(c + 0.48 * w * tv))))
    # --- air pockets: leakage between the (sector) nodes around each pocket; magnets carry their own permeance
    alab, na = ndimage.label(air)
    for N in range(1, na + 1):
        m = alab == N
        if not in_win(m):
            continue
        ring = grow(m, 3) & thick & (~nz if nz is not None else True)
        gr, (gi, gj, keys) = groups(ring, minpix=5)
        keys = np.array(keys)
        for a_ in range(len(gr)):
            for b_ in range(a_ + 1, len(gr)):
                (ni, si), (nj, sj) = gr[a_][0], gr[b_][0]
                if G.nodes[ni].split(".")[0] == G.nodes[nj].split(".")[0]:
                    continue                                       # sectors of one region: linked by iron already
                Ma = (keys[:, 0] == ni) & (keys[:, 1] == si)
                Mb = (keys[:, 0] == nj) & (keys[:, 1] == sj)
                Pi = np.c_[X[gi[Ma], gj[Ma]], Y[gi[Ma], gj[Ma]]]
                Pj = np.c_[X[gi[Mb], gj[Mb]], Y[gi[Mb], gj[Mb]]]
                Pi = Pi[:: max(1, len(Pi) // 300)]
                Pj = Pj[:: max(1, len(Pj) // 300)]
                D = np.sqrt(((Pi[:, None, :] - Pj[None, :, :]) ** 2).sum(-1))
                dmin = D.min(axis=1)
                close = dmin < np.percentile(dmin, 30) * 1.5
                dist = float(np.mean(dmin[close]))
                lng = float(close.mean() * Ma.sum() * h / 3)          # ring is 3 px thick
                G.edges.append(dict(i=ni, si=si, j=nj, sj=sj, kind="leak", d=dist, L=lng,
                                    r=float(RS[m].mean()), theta=float(np.mod(TH[m].mean(), 2 * np.pi))))
    # --- rotor surface bins over one pole [0, tau): node of the nearest thick pixel to r = R_ro - 0.3 mm
    rs = M.R_ro - 0.3e-3
    th = (np.arange(n_bins) + 0.5) * M.tau / n_bins
    nodes, signs = [], []
    for t_ in th:
        q = rs * np.array([np.cos(t_), np.sin(t_)])
        nd, sg = node_at(int(round(q[1] / h + n / 2 - 0.5)), int(round(q[0] / h + n / 2 - 0.5)))
        nodes.append(nd)
        signs.append(sg)
    G.bins = dict(theta=th, node=np.array(nodes), sign=np.array(signs), dth=M.tau / n_bins, r=M.R_ro)
    G.info.update(n_regions=len(win), n_rotor_links=sum(e["kind"] == "rotor" for e in G.edges), n_bridges=sum(e["kind"] == "bridge" for e in G.edges),
                  n_magnets=sum(e["kind"] == "magnet" for e in G.edges), n_leak=sum(e["kind"] == "leak" for e in G.edges),
                  t_s=time.time() - t0, h=h, w_neck=w_neck)
    G._raster = dict(X=X, Y=Y, lab=lab, neck=neck, mag=mag, air=air, iron=iron, NODE=NODE)
    if verbose:
        print(f"tier 1 rotor: {len(win)} regions ({G.info['n_rotor_links']} sector links), {G.info['n_bridges']} bridges, {G.info['n_magnets']} magnets, "
              f"{G.info['n_leak']} leakage paths, {G.info['t_s']:.1f} s")
    return G


def stator_graph(G, M, tooth=None, tooth_split=None):
    if tooth_split is None:
        tooth_split = os.environ.get("LUMPED_TOOTH_SPLIT", "0") == "1"
    """tier 1 for the stator from its description (adds nodes / edges to G): Zs, slot shape, teeth, yoke, winding"""
    s = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in M.slot.items()}
    Zs, spp, p = M.Zs, M.spp, M.p
    pitch = 2 * np.pi / Zs
    W0, H0, H1 = s["W0"], s["H0"], s["H1"]
    depth = M.h_slot
    if M.tooth is not None:
        w_t = M.tooth[0]
    else:                                                          # SlotW21 with parallel teeth: tooth width at the body
        x2 = M.R_si + H0 + H1
        w_t = 2 * (x2 * np.sin(pitch / 2)) - s["W1"]
    r_root = M.R_si + depth
    h_y = M.R_so - r_root
    W1 = s.get("W1", None) or 2 * (M.R_si + H0 + H1) * np.tan(pitch / 2) - w_t
    W2 = 2 * r_root * np.tan(pitch / 2) - w_t
    H2 = depth - H0 - H1
    slot_perm = MU0 * M.la * (H0 / W0 + 2 * H1 / (W0 + W1) + H2 / (3 * (W1 + W2) / 2))
    T = [G.node(f"T{k}") for k in range(spp)]
    Yn = [G.node(f"Y{k}") for k in range(spp)]
    if tooth_split:
        # tooth in two saturable segments (tip + upper half of the conductor zone, lower half): the slot-opening leakage
        # closes between the tooth tops, the conductor-zone leakage between the mid nodes -> the upper tooth carries the
        # gap flux and the opening leakage, the lower tooth also the body leakage (tooth flux varies along the height)
        Mn = [G.node(f"M{k}") for k in range(spp)]
        perm_open = MU0 * M.la * (H0 / W0 + 2 * H1 / (W0 + W1))
        perm_body = MU0 * M.la * H2 / (3 * (W1 + W2) / 2)
        for k in range(spp):
            G.edges.append(dict(i=T[k], si=1.0, j=Mn[k], sj=1.0, kind="tooth", A=w_t * M.la, l=H0 + H1 + H2 / 2, k=k))
            G.edges.append(dict(i=Mn[k], si=1.0, j=Yn[k], sj=1.0, kind="toothlow", A=w_t * M.la, l=H2 / 2, k=k))
            kn, sn = (k + 1, 1.0) if k + 1 < spp else (0, -1.0)
            G.edges.append(dict(i=Yn[k], si=1.0, j=Yn[kn], sj=sn, kind="yoke", A=h_y * M.la,
                                l=pitch * (r_root + h_y / 2), slot=k))
            G.edges.append(dict(i=T[k], si=1.0, j=T[kn], sj=sn, kind="slotleak", P=perm_open, slot=k))
            G.edges.append(dict(i=Mn[k], si=1.0, j=Mn[kn], sj=sn, kind="slotleak", P=perm_body, slot=k))
        G.Mn = Mn
    else:
      for k in range(spp):
        G.edges.append(dict(i=T[k], si=1.0, j=Yn[k], sj=1.0, kind="tooth", A=w_t * M.la, l=depth, k=k))
        kn, sn = (k + 1, 1.0) if k + 1 < spp else (0, -1.0)            # anti-periodic over one pole
        G.edges.append(dict(i=Yn[k], si=1.0, j=Yn[kn], sj=sn, kind="yoke", A=h_y * M.la,
                            l=pitch * (r_root + h_y / 2), slot=k))
        G.edges.append(dict(i=T[k], si=1.0, j=T[kn], sj=sn, kind="slotleak", P=slot_perm, slot=k))
    G.info["stator"] = dict(Zs=Zs, spp=spp, w_t=w_t, depth=depth, h_y=h_y, W0=W0, slot_perm=slot_perm,
                            opening=W0 / M.R_si, gap=M.R_si - M.R_ro, nlay=M.nlay, npcp=M.npcp,
                            winding="conductor matrix [layer, slot, phase] of the JSON / opt (any layers, pitch)")
    G.T, G.Yn = T, Yn
    return G


# ============================================================================ tier 3
class LumpedMEC:
    """lumped nodal MEC from the tier-1 graph; calibration factors c = dict(gap, bridge, leak, slot, tooth, magnet)"""

    def __init__(self, G, M, c=None):
        self.G, self.M = G, M
        self.c = dict(gap=1.0, bridge=1.0, leak=1.0, slot=1.0, tooth=1.0, yoke=1.0, magnet=1.0, rotor=1.0)
        if c:
            self.c.update(c)
        self.Bs = BofH(M.iron_s)
        self.Br_ = BofH(M.iron_r)
        self.nn = len(G.nodes)
        self.free = np.array([k for k in range(self.nn) if k not in G.fixed])
        st = G.info["stator"]
        self.g = st["gap"]
        self.pitch = 2 * np.pi / M.Zs
        self.th_t = np.arange(M.spp) * self.pitch                   # tooth centres (tooth k between slots k-1, k)
        self.half_tip = (self.pitch - st["opening"]) / 2
        self.theta_A, self.seq = None, 1

    # air-gap permeances between rotor bins and teeth for a rotor shift dth [rad mech]
    def gap_edges(self, shift):
        b = self.G.bins
        th = b["theta"] + shift
        k = np.floor(th / self.M.tau).astype(int)
        th = th - k * self.M.tau
        sr = b["sign"] * (-1.0) ** k
        Rg = self.M.R_si
        dA = Rg * b["dth"] * self.M.la
        g = self.g * self.c["gap"]
        out = []
        for t_c in np.r_[self.th_t, self.M.tau]:                    # tooth spp = image of tooth 0
            kk, st = (int(round(t_c / self.pitch)), 1.0)
            if kk == self.M.spp:
                kk, st = 0, -1.0
            d = np.abs(th - t_c)
            d = np.minimum(d, 2 * np.pi - d)
            on = d <= self.half_tip
            x = d - self.half_tip                                   # distance from the tooth edge in the opening
            fr = (~on) & (x < self.pitch - 2 * self.half_tip)
            P = np.zeros_like(th)
            P[on] = MU0 * dA / g
            P[fr] = MU0 * dA / (g + np.pi / 2 * x[fr] * Rg) * 0.5
            m = (P > 0) & (b["node"] >= 0)
            out.append((b["node"][m], sr[m], np.full(m.sum(), self.G.T[kk]), np.full(m.sum(), st), P[m]))
        I = np.concatenate([o[0] for o in out]); SI = np.concatenate([o[1] for o in out])
        J = np.concatenate([o[2] for o in out]); SJ = np.concatenate([o[3] for o in out])
        P = np.concatenate([o[4] for o in out])
        return I, SI, J, SJ, P

    def slot_mmf(self, i_abc):
        """ampere-turns per slot of the pole (sum over layers): conductors / parallel paths x phase current"""
        return np.einsum("lzp,p->z", self.M.wind, i_abc) / self.M.npcp

    # ---------------------------------------------------------------- vectorised assembly (cached per factor set)
    def _static(self):
        """edge arrays independent of shift and current, cached for the current factors c"""
        key = (tuple(sorted(self.c.items())), tuple(e.get("cf", 1.0) for e in self.G.edges), len(self.G.edges))
        if getattr(self, "_skey", None) == key:
            return self._st
        G, c, M = self.G, self.c, self.M
        lin, sat = [], {0: [], 1: []}                              # sat curve 0 = rotor steel, 1 = stator steel
        for e in G.edges:
            k, cf = e["kind"], e.get("cf", 1.0)
            ij = (e["i"], e["si"], e["j"], e["sj"])
            if k == "magnet":
                mur = M.mur_pm
                lin.append(ij + (cf * MU0 * mur * e["w"] * M.la / e["t"], c["magnet"] * e["Br"] * e["t"] / (MU0 * mur)))
            elif k == "leak":
                lin.append(ij + (cf * c["leak"] * MU0 * M.la * e["L"] / e["d"], 0.0))
            elif k == "slotleak":
                lin.append(ij + (cf * c["slot"] * e["P"], 0.0))
            elif k == "rotor":
                sat[0].append(ij + (cf * c["rotor"] * e["A"], e["l"], -1))
            elif k == "bridge":
                sat[0].append(ij + (cf * c["bridge"] * e["w"] * M.la, e["l"], -1))
            elif k in ("tooth", "toothlow"):
                sat[1].append(ij + (cf * c["tooth"] * e["A"], e["l"], -1))
            elif k == "yoke":
                sat[1].append(ij + (cf * c["yoke"] * e["A"], e["l"], e["slot"]))
        lin = np.array(lin, float).reshape(-1, 6)
        st = dict(lin=lin, sat={})
        for g, rows in sat.items():
            r = np.array(rows, float).reshape(-1, 7)
            st["sat"][g] = dict(i=r[:, 0].astype(int), si=r[:, 1], j=r[:, 2].astype(int), sj=r[:, 3], A=r[:, 4],
                                l=r[:, 5], slot=r[:, 6].astype(int))
        tk = "toothlow" if any(e["kind"] == "toothlow" for e in G.edges) else "tooth"
        te = [e for e in G.edges if e["kind"] == tk]
        st["tooth"] = dict(i=np.array([e["i"] for e in te], int), j=np.array([e["j"] for e in te], int),
                           k=np.array([e["k"] for e in te], int), l=np.array([e["l"] for e in te], float),
                           A=np.array([e.get("cf", 1.0) * c["tooth"] * e["A"] for e in te], float))
        self._skey, self._st, self._gcache = key, st, {}
        return st

    def _gap(self, shift):
        self._static()
        k = round(float(shift), 12)
        if k not in self._gcache:
            self._gcache[k] = self.gap_edges(shift)
        return self._gcache[k]

    def solve(self, shift, i_abc, U0=None, tol=1e-9, maxit=80):
        G = self.G
        st = self._static()
        Fs = self.slot_mmf(i_abc)
        gI, gSI, gJ, gSJ, gP = self._gap(shift)
        lin = st["lin"]
        Li = np.r_[gI, lin[:, 0]].astype(int); Lsi = np.r_[gSI, lin[:, 1]]
        Lj = np.r_[gJ, lin[:, 2]].astype(int); Lsj = np.r_[gSJ, lin[:, 3]]
        LP = np.r_[gP, lin[:, 4]]; LF = np.r_[np.zeros_like(gP), lin[:, 5]]
        # saturable edges, two curves
        groups = []
        for g, curve in ((0, self.Br_), (1, self.Bs)):
            s = st["sat"][g]
            F = np.where(s["slot"] >= 0, Fs[np.maximum(s["slot"], 0)], 0.0)
            groups.append((s["i"], s["si"], s["j"], s["sj"], s["A"], s["l"], F, curve))
        nn = self.nn
        # linear part of the Jacobian (constant) and the index pattern of the saturable part
        Jlin = np.zeros(nn * nn)
        for a, sa, b, sb in ((Li, Lsi, Li, Lsi), (Li, Lsi, Lj, -Lsj), (Lj, -Lsj, Li, Lsi), (Lj, -Lsj, Lj, -Lsj)):
            Jlin += np.bincount(a * nn + b, sa * sb * LP, minlength=nn * nn)
        pat = []
        for (i, si, j, sj, A, l, F, B) in groups:
            pat.append((np.r_[i * nn + i, i * nn + j, j * nn + i, j * nn + j], np.r_[si * si, -si * sj, -sj * si, sj * sj]))
        U = np.zeros(nn) if U0 is None else U0.copy()
        for k_, v in G.fixed.items():
            U[k_] = v

        def resid(U, want_J=True):
            phi = LP * (Lsi * U[Li] - Lsj * U[Lj] + LF)
            r = np.bincount(Li, Lsi * phi, minlength=nn) - np.bincount(Lj, Lsj * phi, minlength=nn)
            Jm = Jlin.copy() if want_J else None
            for (i, si, j, sj, A, l, F, B), (ix, sg) in zip(groups, pat):
                if len(i) == 0:
                    continue
                H = (si * U[i] - sj * U[j] + F) / l
                Bv, dB = B(H)
                ph = A * Bv
                r += np.bincount(i, si * ph, minlength=nn) - np.bincount(j, sj * ph, minlength=nn)
                if want_J:
                    Jm += np.bincount(ix, sg * np.tile(A * dB / l, 4), minlength=nn * nn)
            return r, (Jm.reshape(nn, nn) if want_J else None)

        f = self.free
        for it in range(maxit):
            r, Jm = resid(U)
            res = np.abs(r[f]).max()
            if res < tol:                                        # flux balance per node [Wb]
                break
            dx = np.linalg.solve(Jm[np.ix_(f, f)], -r[f])
            n0 = np.linalg.norm(r[f])
            lam = 1.0
            for _ in range(30):                                  # backtracking line search on |r|
                Ut = U.copy()
                Ut[f] += lam * dx
                rt, _ = resid(Ut, want_J=False)
                if np.linalg.norm(rt[f]) < (1 - 1e-4 * lam) * n0:
                    break
                lam *= 0.5
            U = Ut
        # tooth fluxes (tip -> root); with split teeth the lower segment (gap flux + all slot leakage, as before)
        t = st["tooth"]
        phi_t = np.zeros(self.M.spp)
        if len(t["i"]):
            Bv, _ = self.Bs((U[t["i"]] - U[t["j"]]) / t["l"])
            np.add.at(phi_t, t["k"], t["A"] * Bv)
        return U, phi_t, it, res

    def edge_flux(self, U, i_abc):
        """flux [Wb] of every bridge / magnet edge (i -> j) for node potentials U; nan for the other kinds"""
        c = self.c
        out = np.full(len(self.G.edges), np.nan)
        for n, e in enumerate(self.G.edges):
            dU = e["si"] * U[e["i"]] - e["sj"] * U[e["j"]]
            if e["kind"] == "magnet":
                mur = self.M.mur_pm
                P = e.get("cf", 1.0) * MU0 * mur * e["w"] * self.M.la / e["t"]
                out[n] = P * (dU + c["magnet"] * e["Br"] * e["t"] / (MU0 * mur))
            elif e["kind"] == "bridge":
                out[n] = e.get("cf", 1.0) * c["bridge"] * e["w"] * self.M.la * B_eval(self.Br_, dU / e["l"])
        return out

    def linkage(self, phi_t):
        """phase flux linkages from the tooth fluxes: la A at slot z = cumulative tooth flux (anti-periodic)"""
        S = phi_t.sum()
        As = -S / 2 + np.cumsum(phi_t)                             # la * A at slots 0..spp-1
        return (2 * self.M.p / self.M.npcp) * np.einsum("lzp,z->p", self.M.wind, As)

    def shifts(self):
        return [k * self.M.tau / 6 for k in range(6)]               # 6 x 10 deg el over 60 deg el, as the meshed MEC

    def calibrate(self):
        out = []
        U = None
        for sh in self.shifts():
            U, ph, it, res = self.solve(sh, np.zeros(3), U)
            out.append(self.linkage(ph))
        out = np.array(out)
        al = 2 / 3 * (out[:, 0] - out[:, 1] / 2 - out[:, 2] / 2)
        be = (out[:, 1] - out[:, 2]) / np.sqrt(3)
        ang = np.unwrap(np.angle(al + 1j * be))
        th_d = self.M.p * (self.M.tau / 2 + np.array(self.shifts()))
        self.seq = 1 if ang[-1] > ang[0] else -1
        self.theta_A = float(np.angle(np.mean(np.exp(1j * (self.seq * th_d - ang)))))
        return float(np.abs(al + 1j * be).mean())

    def point(self, Id, Iq):
        res, U = [], None
        q = 2 * np.pi / 3
        for sh in self.shifts():
            te = self.seq * self.M.p * (self.M.tau / 2 + sh) - self.theta_A
            i_abc = np.array([Id * np.cos(te - a) - Iq * np.sin(te - a) for a in (0, q, -q)])
            if self.seq < 0:
                i_abc = i_abc[[0, 2, 1]]
            U, ph, it, r = self.solve(sh, i_abc, U)
            if r > 1e-7:                                         # warm start failed: cold start
                U, ph, it, r = self.solve(sh, i_abc, None)
            psi = self.linkage(ph)
            if self.seq < 0:
                psi = psi[[0, 2, 1]]
            c_ = 2 / 3 * np.array([np.cos(te), np.cos(te - q), np.cos(te + q)])
            s_ = -2 / 3 * np.array([np.sin(te), np.sin(te - q), np.sin(te + q)])
            res.append((c_ @ psi, s_ @ psi))
        pd, pq = np.mean(res, axis=0)
        return dict(Id=Id, Iq=Iq, psi_d=pd, psi_q=pq, T_dq=1.5 * self.M.p * (pd * Iq - pq * Id))


def B_eval(curve, H):
    B, _ = curve(np.array([H]))
    return float(B[0])


# ============================================================================ calibration on tier-2 points
CLASSES = ("gap", "bridge", "leak", "slot", "tooth", "yoke", "magnet", "rotor")


def fit(L, pts, psi_m=None, classes=CLASSES, verbose=True):
    """least-squares fit of the per-class factors to meshed-MEC psi_d, psi_q at a few points (dicts Id, Iq, psi_d,
    psi_q) and optionally psi_m; factors in [0.2, 5] (log). Parameter fit, not a design optimisation."""
    from scipy.optimize import least_squares
    scale = max(abs(p["psi_q"]) for p in pts)

    def res(x):
        L.c.update({k: float(np.exp(v)) for k, v in zip(classes, x)})
        pm = L.calibrate()
        r = []
        for p in pts:
            q = L.point(p["Id"], p["Iq"])
            r += [(q["psi_d"] - p["psi_d"]) / scale, (q["psi_q"] - p["psi_q"]) / scale]
        if psi_m is not None:
            r.append((pm - psi_m) / scale)
        return np.array(r)

    t0 = time.time()
    sol = least_squares(res, np.zeros(len(classes)), bounds=(np.log(0.2), np.log(5)), diff_step=1e-3, xtol=1e-6)
    L.c.update({k: float(np.exp(v)) for k, v in zip(classes, sol.x)})
    L.calibrate()
    if verbose:
        print(f"fit: {sol.nfev} evaluations, {time.time() - t0:.0f} s, rms {np.sqrt(np.mean(sol.fun ** 2)) * scale * 1e3:.2f} mWb; "
              + ", ".join(f"{k} {L.c[k]:.3f}" for k in classes))
    return sol
