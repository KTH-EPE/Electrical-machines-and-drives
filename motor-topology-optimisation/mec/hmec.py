# -*- coding: utf-8 -*-
"""
Hybrid magnetic equivalent circuit (HMEC) after Song, Jo & Kim, "Analysis of an IPMSM Hybrid Magnetic Equivalent
Circuit", Energies 14 (2021) 5011, doi:10.3390/en14165011 - open-circuit air-gap flux density, phase flux linkage,
no-load EMF and cogging torque - generalised from the paper's fixed bar / V / DB / DV / delta circuits to any pocket
rotor of topo/ (pole frame, d axis on +x, both halves of the pole).

Paper ingredients kept:
  - rotor and stator iron reluctance neglected (paper eq. 8);
  - lumped elements: magnet (remanent flux phi_r = Br w_m L, reluctance R_m), barrier leakage (air pocket next to the
    magnet), bridges, air gap per gap region (paper eq. 4-7, 30-31, Table 2);
  - slotless gap flux density = piecewise constant per gap region with linear ramps across the pocket ends
    (paper eq. 1, 33; zero over the q-axis region);
  - slot factor G(theta) from Carter's gap function with Hanselman's 0.7 slot-opening range (paper eq. 16-20), the
    minimum G_min from the rotor-side circuit (paper eq. 17, 19, 32), teeth correction by flux conservation
    (paper eq. 13-15);
  - B(theta, alpha) = B_slotless(theta - alpha) G(theta) (eq. 24); flux linkage from the winding (eq. 25-26), EMF as
    its derivative (eq. 27), cogging torque from the air-gap energy (eq. 28-29).
Generalisation (needed for arbitrary rotors, not in the paper):
  - the circuit topology is read from a raster of the pole instead of being drawn per rotor type: thick iron
    regions (morphological opening, necks < 2 r_open removed) are the nodes (the one under the q axis = rotor core,
    scalar potential 0 by anti-periodicity), magnets / necks (bridges, posts, webs) / air pockets between two nodes are
    the branches; nodes reaching the rotor surface feed a gap region;
  - bridges saturate on the rotor B-H curve (nonlinear nodal solve); the paper uses fixed bridge reluctances and names
    the neglected bridge saturation as an error source;
  - Carter's coefficient on the gap reluctance and the tooth correction as flux conservation over one slot pitch;
  - the winding enters through its conductor matrix (any distributed / short-pitched double layer), the flux linkage
    through the bore vector potential A(theta) = r_si int B dtheta at the slot centres.

    python -m mec.hmec data/machines/KTH_IPMSM_v2A.json          (quick look: psi_m, plateau B, cogging p-p)
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from os.path import dirname, abspath

import numpy as np
from matplotlib.path import Path
from scipy import ndimage as ndi
from scipy.optimize import least_squares

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

MU0 = 4e-7 * np.pi


# ============================================================================ machine data
@dataclass
class Stator:
    p: int
    Zs: int
    r_ro: float
    r_si: float
    la: float
    w0: float                     # slot opening [m]
    wind: np.ndarray              # [layer, slot in one pole, phase] signed conductors
    npcp: int
    Br: float
    mur: float
    bh_H: np.ndarray
    bh_B: np.ndarray
    slot0: float = None           # angle of the centre of slot 0 [rad mech] (default half a slot pitch)

    @property
    def g(self):
        return self.r_si - self.r_ro

    @property
    def tau_s(self):
        return 2 * np.pi / self.Zs

    def B_of_H(self, H):
        H = np.abs(H)
        Hm, Bm = self.bh_H[-1], self.bh_B[-1]
        return np.where(H <= Hm, np.interp(H, self.bh_H, self.bh_B), Bm + MU0 * (H - Hm))

    def carter(self):
        b, g = self.w0, self.g
        gam = 4 / np.pi * (b / (2 * g) * np.arctan(b / (2 * g)) - np.log(np.sqrt(1 + (b / (2 * g)) ** 2)))
        ts = self.tau_s * self.r_si
        return ts / (ts - gam * g)


def stator_from_json(path, T_mag=None):
    """stator / winding / magnet / rotor B-H from a pyleecan machine JSON (as mec.pmsm_json.JsonPMSM reads it)"""
    M = json.load(open(path))
    R, S = M["rotor"], M["stator"]
    W = S["winding"]
    p = int(W["p"])
    Zs = int(S["slot"]["Zs"])
    spp = Zs // (2 * p)
    wm = np.array(W["wind_mat"], float)[:, 0, :spp, :]
    mag = None
    for h in R["hole"]:
        for k in range(8):
            m = (h.get("magnet_dict") or {}).get(f"magnet_{k}")
            if m:
                mag = m["mat_type"]["mag"]
    Br = float(mag["Brm20"]) * (1 + (float(mag["alpha_Br"]) * (T_mag - 20) if T_mag is not None else 0.0))
    bh = np.array(R["mat_type"]["mag"]["BH_curve"]["value"])
    o = np.argsort(bh[:, 1])
    H, B = bh[o, 0], bh[o, 1]
    if B[0] > 0:
        H, B = np.r_[0.0, H], np.r_[0.0, B]
    return Stator(p=p, Zs=Zs, r_ro=float(R["Rext"]), r_si=float(S["Rint"]), la=float(S["L1"]),
                  w0=float(S["slot"]["W0"]), wind=wm, npcp=int(W["Npcp"]), Br=Br, mur=float(mag["mur_lin"]),
                  bh_H=H, bh_B=B)


# ============================================================================ circuit extraction (tier-1 style)
@dataclass
class Circuit:
    nodes: list                    # node ids (thick-iron component labels), node 0 = rotor core
    arcs: dict                     # node -> list of (theta1, theta2) surface arcs [rad from the d axis, half pole]
    magnets: list                  # (back node, front node, F [A], R [A/Wb]), half pole
    bridges: list                  # (node a, node b, width [m], length [m]), half pole
    leaks: list                    # (node a, node b, R [A/Wb]), half pole
    info: dict = field(default_factory=dict)


def _rasterise(holes, st, h, pad_deg=3.0, r_in=None):
    """Cartesian raster of the pole + mirror padding across the d and q axes; codes 1 iron, 2 magnet, 0 air, -1 out"""
    tau = np.pi / st.p
    r_in = r_in if r_in is not None else 0.4 * st.r_ro
    th_hi = tau / 2 + np.radians(pad_deg)
    th_lo = -np.radians(pad_deg)
    xs = np.arange(r_in * np.cos(th_hi) - h, st.r_ro + h, h)
    ys = np.arange(st.r_ro * np.sin(th_lo) - h, st.r_ro * np.sin(min(th_hi, np.pi / 2)) + h, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    R, TH = np.hypot(X, Y), np.arctan2(Y, X)
    out = (R > st.r_ro) | (R < r_in) | (TH > th_hi) | (TH < th_lo)
    code = np.where(out, -1, 1)
    xy = np.c_[X.ravel(), Y.ravel()]
    mag_id = np.full(X.shape, -1)
    q = np.exp(1j * tau)                                   # reflection about the q axis: z -> conj(z) * e^{j tau}
    for k, (kind, poly, ang) in enumerate(holes):
        z = np.asarray(poly, complex)
        for zz in (z, np.conj(z) * q):
            ins = Path(np.c_[zz.real, zz.imag]).contains_points(xy).reshape(X.shape) & ~out
            if kind == "magnet":
                code[ins] = 2
                if zz is z:
                    mag_id[ins] = k
            else:
                code[ins] = 0
    return xs, ys, R, TH, code, mag_id


def extract(holes, st, h=0.1e-3, surf=0.25e-3, alpha=0.6, d_end=2.5e-3):
    """pocket list [m] -> lumped circuit of the half pole (theta in [0, tau/2]).
    Iron regions and necks by the watershed segmentation of mec/lumped.py (basins of the distance transform, merged
    while saddle radius > alpha x smaller peak radius): thin pole-piece edges stay with their region, posts of any
    width are necks."""
    from mec.lumped import segment_iron
    tau = np.pi / st.p
    xs, ys, R, TH, code, mag_id = _rasterise(holes, st, h)
    iron = code == 1
    dom = (TH >= 0) & (TH <= tau / 2) & (code >= 0)
    lab, necks = segment_iron(iron, h, alpha=alpha)
    n = int(lab.max())
    inner = dom & iron & (R < R[dom].min() + 2e-3)
    core = np.bincount(lab[inner], minlength=n + 1)
    core[0] = 0
    core_lab = int(np.argmax(core))
    dom_labels = set(np.unique(lab[dom & iron]).tolist()) - {0}
    nid = {core_lab: 0}
    nodes = [0]

    def node_of(l):
        if l not in nid:
            nid[l] = len(nodes)
            nodes.append(nid[l])
        return nid[l]

    # surface arcs (domain only), run-length over the angle-sorted rim pixels
    rim = dom & (R >= st.r_ro - surf)
    # pocket ends under the surface (bridge zone, paper theta_a .. theta_b): rim angles with air within d_end
    deep = dom & (code == 0) & (R >= st.r_ro - d_end)
    nb_ = int(np.ceil((tau / 2) / np.radians(0.05)))
    binof = lambda t: np.clip((t / (tau / 2) * nb_).astype(int), 0, nb_ - 1)
    over = np.zeros(nb_, bool)
    over[binof(TH[deep])] = True
    over = ndi.binary_closing(over, iterations=2) | over
    lab_rim = np.where(over[binof(TH)], -1, lab)
    th_rim, l_rim = TH[rim], lab_rim[rim]
    o = np.argsort(th_rim)
    th_rim, l_rim = th_rim[o], l_rim[o]
    arcs = {}
    cur, start, prev = None, None, None
    for t, l in zip(th_rim, l_rim):
        if l != cur:
            if cur and cur > 0:
                arcs.setdefault(cur, []).append((start, prev))
            cur, start = l, t
        prev = t
    if cur and cur > 0:
        arcs.setdefault(cur, []).append((start, prev))
    # over-pocket intervals [rad]
    ov, k = [], 0
    while k < nb_:
        if over[k]:
            j = k
            while j + 1 < nb_ and over[j + 1]:
                j += 1
            ov.append((k * (tau / 2) / nb_, (j + 1) * (tau / 2) / nb_))
            k = j + 1
        else:
            k += 1
    surf_nodes = {}
    for l, a_ in arcs.items():
        if l == core_lab:
            continue
        if sum(b_ - x for x, b_ in a_) < np.radians(0.2):
            continue
        surf_nodes[node_of(l)] = [(max(x, 0.0), min(b_, tau / 2)) for x, b_ in a_]
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    def adjacent(mask, grow):
        ring = ndi.binary_dilation(mask, iterations=grow) & ~mask & iron
        c = np.bincount(lab[ring], minlength=n + 1)
        c[0] = 0
        return [int(i) for i in np.argsort(c)[::-1] if c[i] > 0 and int(i) in dom_labels]

    magnets = []
    for k, (kind, poly, ang) in enumerate(holes):
        if kind != "magnet":
            continue
        m = (mag_id == k) & dom
        if m.sum() < 4:
            continue
        ls = []
        for grow in (3, 8, 20):
            ls = adjacent(m, grow)
            if len(ls) >= 2:
                break
        if len(ls) < 2:
            continue
        a, b = ls[0], ls[1]
        u = np.array([np.cos(ang), np.sin(ang)])
        proj = np.c_[X[m], Y[m]] @ u
        hm = proj.max() - proj.min() + h
        wm = m.sum() * h * h / hm

        def side(l):
            ring = ndi.binary_dilation(m, iterations=8) & (lab == l)
            return np.c_[X[ring], Y[ring]].mean(0) @ u
        back, front = (a, b) if side(a) < side(b) else (b, a)
        Rm = hm / (MU0 * st.mur * wm * st.la)
        magnets.append((node_of(back), node_of(front), st.Br * wm * st.la * Rm, Rm, dict(h=hm, w=wm, k=k)))
    bridges = []
    for nk in necks:
        a, b = nk["a"], nk["b"]
        ra, ca = nk["pa"]
        t_s = TH[ra, ca]
        if t_s < -h / st.r_ro or t_s > tau / 2 + h / st.r_ro:
            continue                                      # saddle in the padding (mirror copy)
        if a not in dom_labels or b not in dom_labels:
            continue
        w = nk["w"]
        if abs(t_s) < 2 * h / max(R[ra, ca], 1e-3):        # post on the d axis: half of it per half pole
            w = w / 2
        bridges.append((node_of(a), node_of(b), w, nk["l"]))
    # air pockets: barrier leakage between the two regions a pocket separates, as the permeance of straight flux
    # tubes from each face pixel of one region to the nearest pixel of the other (mean of both directions)
    air = code == 0
    al, an = ndi.label(air, structure=np.ones((3, 3)))
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    # iron next to a neck carries the neck's MMF drop (not at node potential): no barrier-leakage faces there
    excl = np.zeros(iron.shape, bool)
    for nk in necks:
        rr = max(nk["l"], 2 * nk["w"]) / h
        for (ra, ca) in (nk["pa"], nk["pb"]):
            r0, r1 = int(max(ra - rr - 1, 0)), int(min(ra + rr + 2, iron.shape[0]))
            c0, c1 = int(max(ca - rr - 1, 0)), int(min(ca + rr + 2, iron.shape[1]))
            gy, gx = np.mgrid[r0:r1, c0:c1]
            excl[r0:r1, c0:c1] |= (gy - ra) ** 2 + (gx - ca) ** 2 <= rr ** 2
    leaks = []
    for i in range(1, an + 1):
        m = al == i
        md = m & dom
        if md.sum() < 4:
            continue
        ls = adjacent(m, 2)
        if len(ls) < 2:
            continue
        a, b = ls[0], ls[1]
        sl = ndi.find_objects(ndi.binary_dilation(m, iterations=4).astype(int))[0]
        mm, mdd, L_ = m[sl], md[sl], lab[sl]
        P = 0.0
        for x, y in ((a, b), (b, a)):
            ex = excl[sl]
            face = mdd & ndi.binary_dilation((L_ == x) & ~ex, structure=cross)
            dy = ndi.distance_transform_edt(~((L_ == y) & ~ex)) * h
            ok = face & (dy > 0)
            # only tubes that stay in this pocket: distance through the pocket <= straight distance + 1 pixel
            P += 0.5 * MU0 * st.la * np.sum(h / np.maximum(dy[ok], h))
        if P > 0:
            leaks.append((node_of(a), node_of(b), 1.0 / P))
    info = dict(n_nodes=len(nodes), n_surface=len(surf_nodes), n_magnets=len(magnets), n_bridges=len(bridges),
                n_leaks=len(leaks), core_on_surface=core_lab in arcs,
                core_arcs=[(max(x, 0.0), min(b_, tau / 2)) for x, b_ in arcs.get(core_lab, [])], over_pocket=ov)
    return Circuit(nodes=nodes, arcs=surf_nodes, magnets=magnets, bridges=bridges, leaks=leaks, info=info)


# ============================================================================ nodal solve + slotless gap profile
class HMEC:
    def __init__(self, holes, st: Stator, n_theta=3600, **kw):
        t0 = time.time()
        self.st = st
        self.c = extract(holes, st, **kw)
        self.t_extract = time.time() - t0
        self.kc = st.carter()
        self.rg = 0.5 * (st.r_ro + st.r_si)
        self.tau = np.pi / st.p
        self._profile()
        self._solve()
        self._slot_factor()
        self.t_total = time.time() - t0

    # ---- gap regions: plateau = node arcs, ramps across the pocket ends (half to each side)
    def _profile(self):
        segs = sorted((a, b, nd) for nd, arcs in self.c.arcs.items() for a, b in arcs)
        self.segs = segs
        span = {nd: 0.0 for nd in self.c.arcs}
        for i, (a, b, nd) in enumerate(segs):
            lo = 0.0 if (i == 0 and a < np.radians(0.2)) else ((a + segs[i - 1][1]) / 2 if i > 0 else a)
            hi = (b + segs[i + 1][0]) / 2 if i < len(segs) - 1 else b + 0.5 * self._ramp_out(b)
            span[nd] += max(hi - lo, 0.0)
        self.span = span                                  # effective angular width per node (half pole)

    def _ramp_out(self, th):
        """ramp beyond the outermost node arc toward q: across the pocket end (over-pocket stretch), else up to the
        next core iron / q axis (at most 3 deg)"""
        for a, b in self.c.info.get("over_pocket", []):
            if b > th + 1e-9 and a <= th + np.radians(0.3):
                return b - th
        nxt = self.tau / 2
        for a, b in self.c.info.get("core_arcs", []):
            if a > th + 1e-9:
                nxt = min(nxt, a)
        return max(min(nxt - th, np.radians(3.0)), 0.0)

    def _solve(self):
        st, c = self.st, self.c
        n = len(c.nodes)
        Rg = {nd: self.kc * st.g / (MU0 * self.rg * sp * st.la) for nd, sp in self.span.items() if sp > 0}
        self.Rg = Rg

        def flux_bridge(dU, w, l):
            return np.sign(dU) * st.B_of_H(dU / l) * w * st.la

        def residual(U1):
            U = np.r_[0.0, U1]
            r = np.zeros(n)
            for a, b, F, Rm, _ in c.magnets:              # flux from back a to front b
                ph = (F - (U[b] - U[a])) / Rm
                r[a] -= ph
                r[b] += ph
            for a, b, w, l in c.bridges:                  # flux from a to b
                ph = flux_bridge(U[a] - U[b], w, l)
                r[a] -= ph
                r[b] += ph
            for a, b, Rl in c.leaks:
                ph = (U[a] - U[b]) / Rl
                r[a] -= ph
                r[b] += ph
            for nd, R in Rg.items():                      # node -> stator (0)
                r[nd] -= U[nd] / R
            return r[1:]
        if n == 1:
            self.U = np.zeros(1)
        else:
            sol = least_squares(residual, np.full(n - 1, 100.0), xtol=1e-12, ftol=1e-14, gtol=1e-14, method="lm")
            self.U = np.r_[0.0, sol.x]
            self.res = float(np.abs(sol.fun).max()) if len(sol.fun) else 0.0
        self.Bn = {nd: self.U[nd] / Rg[nd] / (self.rg * self.span[nd] * st.la) for nd in Rg}
        # rotor-side admittance per surface node (for G_min, paper eq. 17 / 19): sum of branch admittances
        Y = {nd: 0.0 for nd in Rg}
        U = self.U
        for a, b, F, Rm, _ in c.magnets:
            for x in (a, b):
                if x in Y:
                    Y[x] += 1 / Rm
        for a, b, w, l in c.bridges:
            dU = U[a] - U[b]
            Hb = max(abs(dU) / l, 1.0)
            dB = (st.B_of_H(Hb * 1.01) - st.B_of_H(Hb * 0.99)) / (0.02 * Hb)
            ya = dB * w * st.la / l
            for x in (a, b):
                if x in Y:
                    Y[x] += ya
        for a, b, Rl in c.leaks:
            for x in (a, b):
                if x in Y:
                    Y[x] += 1 / Rl
        self.Yrot = Y

    def slotless(self, th):
        """slotless B_r(theta) [T], theta from the rotor d axis [rad mech], anti-periodic over a pole"""
        tau = self.tau
        t = np.mod(np.asarray(th, float) + tau / 2, 2 * tau) - tau / 2   # (-tau/2, 3 tau/2)
        sgn = np.where(t > tau / 2, -1.0, 1.0)
        t = np.where(t > tau / 2, t - tau, t)
        t = np.abs(t)
        kx, ky = [], []
        for a, b, nd in self.segs:
            B = self.Bn.get(nd, 0.0)
            kx += [a, b]
            ky += [B, B]
        if not kx:
            return np.zeros_like(t)
        b_last = kx[-1]
        kx.append(min(b_last + self._ramp_out(b_last), tau / 2))
        ky.append(0.0)
        if kx[0] > 0:
            kx.insert(0, 0.0)
            ky.insert(0, ky[0])
        kx, ky = np.array(kx), np.array(ky)
        o = np.argsort(kx, kind="stable")
        return sgn * np.interp(t, kx[o], ky[o], right=0.0)

    # ---- slot factor (paper eq. 16-20), teeth correction by flux conservation (eq. 13-15)
    def _slot_factor(self):
        st = self.st
        th_sp = st.tau_s
        th_so = st.w0 / st.r_si
        self.th_tr = th_sp - 2 * 0.7 * th_so              # eq. 18 (full width)
        A = {nd: self.rg * self.span[nd] * st.la for nd in self.Yrot}
        Gm = []
        wts = []
        for nd, Y in self.Yrot.items():
            X = Y / (MU0 * A[nd]) if Y > 0 else 0.0        # eq. 17: X = (rotor-side admittance) / (mu0 A_g)
            g = st.g
            G = (1 / g + X) / (1 / g + X * (1 + np.pi * st.r_si * th_so / (4 * g)))   # eq. 19
            Gm.append(G)
            wts.append(abs(self.Bn.get(nd, 0.0)) * A[nd])
        self.Gmin = float(np.average(Gm, weights=wts)) if Gm and sum(wts) > 0 else 0.45
        # flux conservation over one slot pitch: mean of C G = 1/kc * kc ... the slotless profile already carries the
        # Carter gap (mean B over the pitch), so C = 1 / mean(G)
        x = np.linspace(-th_sp / 2, th_sp / 2, 2001)
        self.Cg = 1.0 / np.mean(self.G_local(x))

    def G_local(self, x):
        """slot factor vs the angle from the slot-opening centre... here x from the TOOTH centre (paper eq. 20)"""
        st = self.st
        th_sp, th_so = st.tau_s, st.w0 / st.r_si
        ax = np.abs(np.mod(np.asarray(x) + th_sp / 2, th_sp) - th_sp / 2)
        G = np.ones_like(ax)
        m = ax >= self.th_tr / 2
        G[m] = (1 + self.Gmin) / 2 + (1 - self.Gmin) / 2 * np.cos(np.pi * (ax[m] - 0.5 * self.th_tr) / (0.7 * th_so))
        return G

    def G(self, theta):
        """slot factor at stator angle theta [rad mech]; slot centres at slot0 + k tau_s"""
        s0 = self.st.slot0 if self.st.slot0 is not None else self.st.tau_s / 2
        return self.Cg * self.G_local(np.asarray(theta) - s0 - self.st.tau_s / 2)

    def B(self, theta, alpha):
        """air-gap B_r at stator angle theta for the rotor d axis at alpha (eq. 24)"""
        return self.slotless(np.asarray(theta) - alpha) * self.G(theta)

    # ---- flux linkage, EMF, cogging
    def flux_linkage(self, alphas, n_theta=7200):
        st = self.st
        tau = self.tau
        th = (np.arange(n_theta) + 0.5) * 2 * tau / n_theta        # one pole pair
        dth = 2 * tau / n_theta
        spp = st.Zs // (2 * st.p)
        s0 = st.slot0 if st.slot0 is not None else st.tau_s / 2
        k = np.arange(2 * spp)
        th_k = s0 + k * st.tau_s
        c = np.concatenate([st.wind, -st.wind], axis=1)            # [layer, slot in the pole pair, phase]
        cs = c.sum(0)                                              # [slot, phase]
        out = []
        for al in np.atleast_1d(alphas):
            Bt = self.B(th, al)
            A = st.r_si * np.cumsum(Bt) * dth
            A -= A.mean()
            Ak = np.interp(th_k, th, A, period=2 * tau)
            out.append(st.p / st.npcp * st.la * (cs * Ak[:, None]).sum(0))
        return np.array(out)                                       # [alpha, phase] [Wb]

    def cogging(self, alphas, n_theta=14400):
        st = self.st
        th = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
        dth = 2 * np.pi / n_theta
        W = []
        for al in np.atleast_1d(alphas):
            Bt = self.B(th, al)
            W.append(st.la / (2 * MU0) * (st.r_si ** 2 - st.r_ro ** 2) / 2 * np.sum(Bt ** 2) * dth)
        W = np.array(W)
        al = np.atleast_1d(alphas)
        return np.gradient(W, al)                                  # eq. 29 (T = dW/dalpha)


def psi_m(lam):
    """open-circuit flux-linkage amplitude (Clarke), as mec.pmsm_json.JsonPMSM.calibrate"""
    al = 2 / 3 * (lam[:, 0] - lam[:, 1] / 2 - lam[:, 2] / 2)
    be = (lam[:, 1] - lam[:, 2]) / np.sqrt(3)
    return float(np.abs(al + 1j * be).mean())


def summary(h: HMEC):
    st = h.st
    al = np.linspace(0, 2 * np.pi / st.p, 145)[:-1]
    lam = h.flux_linkage(al)
    cog_al = np.linspace(0, st.tau_s, 73)
    T = h.cogging(cog_al)
    return dict(psi_m=psi_m(lam), Bn={int(k): float(v) for k, v in h.Bn.items()}, Gmin=h.Gmin, kc=h.kc,
                cog_pp=float(T.max() - T.min()), t=h.t_total, circuit=h.c.info,
                magnets=[(a, b, round(F, 1), round(R / 1e6, 3)) for a, b, F, R, _ in h.c.magnets],
                bridges=[(a, b, round(w * 1e3, 2), round(l * 1e3, 2)) for a, b, w, l in h.c.bridges])


def main():
    from mec.pmsm_json import JsonPMSM
    path = sys.argv[1]
    st = stator_from_json(path)
    M = JsonPMSM(path, nth=144, hr=0.5e-3, hs=0.5e-3)
    h = HMEC(M.holes, st)
    print(json.dumps(summary(h), indent=1))


if __name__ == "__main__":
    main()
