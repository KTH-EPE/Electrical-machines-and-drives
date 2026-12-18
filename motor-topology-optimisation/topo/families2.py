# -*- coding: utf-8 -*-
"""
Mechanically realistic rotor families for the topology VAE, dataset v2 (D5.5, 2026-12-10).

Why: the pyleecan families of topo.families (dataset v1) have sharp pocket corners, magnet corners on the iron and
plain bridges; 6 of 726 sampled rotors pass 305 MPa at 24 360 rpm, none after filleting (topo/out/diag3c, diag4). The
latent search could only move in that thin feasible corner.

Generator: the shape-optimisation parametrisation opt.rotor_param (V layer + U layer = bottom segment S + arm A, centre
posts D / C, post B, outer bridges t_br with tilted cuts, fillets r_c / r_E / r_A), with layers switched on and off:

    VU  V + S + A (v2A / v2B topology)      V   V only          U   S + A (single U / deep V)
    VS  V + S (V over a bar)                S   S + air arm (single bar, end barriers up to the outer bridge;
                                                 until 2026-12-15 S only, which short-circuited the bar: psi_m ~ 0)
Display names (reports, figures; 2026-12-12): S -> B ("Bar": two flat magnets either side of the centre post C, axis
phiS 60-100 deg from the d-axis, i.e. flat to a shallow V), VS -> VB. The internal keys stay S / VS (datasets on
Arrhenius store family="S"/"VS"; S is also the name of the bottom segment of the U layer in opt.rotor_param).

All 17 rotor variables from the opt bounds (opt.nsga2.BOUNDS) plus fillets and cut tilts; stator w_t, d_s as the
conditions. Each candidate passes the generic rules (topo.core.checks_generic), the fillet / end-void checks of the
kept voids and the centrifugal stress FE (sigma <= ACCEPT x limit, 0.2 s per rotor). Output layout as topo.families
(designs/*.json, img/*.npz), so topo.labels and mec.vae run unchanged.

    python -m topo.families2 sample results/topo_v2 --n 2400 --workers 256
    python -m topo.families2 gallery results/topo_v2 topo/out/families2.png
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo.core import checks_generic, image, to_json      # noqa: E402

IMG_RI = 38e-3
ACCEPT = np.inf                    # stress is a label, not a filter (2026-12-15: the speed limit may change);
                                   # topo_v2 (VU/V/U/S/VS) was sampled with 1.15 x the limit
VARIANTS = dict(VU="VSA", V="V", U="SA", VS="VS", S="S", B="V", VB="VSA", BB="VSA")
# Bar families after the textbook bar-type IPM (2026-12-15, user review of the D5.5 slides):
#   B   single flat bar: one straight magnet perpendicular to the d-axis (the V layer at phiV ~ 90 deg, split by the
#       centre post D for stress), its ends run into end voids up to the outer bridges
#   VB  V + bar: flat bar (V layer, phiV ~ 90) OUTSIDE, between the air gap and an inner V (S tilted + air arm A)
#   BB  double bar: two flat bars (V layer outside, S inside + air arm A to the outer bridge)
# With 8 poles a straight chord reaches the bridges only within ~7 mm of the surface (pole half-angle 22.5 deg), so the
# inner bar of BB and the inner V of VB end in an air arm towards the bridge instead of a straight chord.
# The old keys S (bar deep in the iron, ends short-circuited, psi_m ~ 0) and VS (V over a deep bar) stay for the
# datasets already on Arrhenius but are not sampled any more (SAMPLED).
AIR = dict(VB="A", BB="A")
# flat bars are ONE magnet per pole (no centre post): the two half-pole magnets of these layers (axis forced to 90 deg)
# are merged into one rectangle across the d-axis and the centre-post voids (k_in) are dropped
MERGE = dict(B="V", VB="V", BB="VS")
SAMPLED = ("VU", "V", "U", "B", "VB", "BB")
LABEL = dict(VU="V+U", V="V", U="U", VS="V/bar (old)", S="bar (old)", B="Bar", VB="V+Bar", BB="Double bar")       # display names
EXTRA = dict(r_c=(0.6, 1.5), r_E=(1.0, 3.0), r_A=(1.0, 3.0), tiltE=(0.0, 40.0), tiltA=(0.0, 20.0))


# single-layer variants carry all the magnet: wider ranges than the two-layer opt bounds
WIDER = dict(V=dict(wV=(6.0, 22.0), tV=(2.5, 7.0)), S=dict(wS=(6.0, 20.0), tS=(3.0, 8.0)),
             U=dict(wS=(4.0, 14.0), tS=(3.0, 7.0), tA=(3.0, 7.0)),
             B=dict(wV=(8.0, 20.0), tV=(2.5, 7.0), phiV=(90.0, 90.0)),
             VB=dict(phiV=(90.0, 90.0), wV=(5.0, 11.0), hV=(0.5, 2.0), phiS=(55.0, 72.0)),
             BB=dict(phiV=(90.0, 90.0), wV=(5.0, 11.0), hV=(0.5, 2.0), phiS=(90.0, 90.0)))
# narrower outer bar for VB / BB (2026-12-15 probe): wide or deep outer bars hit the inner layer (rib / fillet / qA);
# geometric acceptance B 40 %, VB 6 %, BB 10 % (was 0.8-1.2 % for VB / BB)
WIDER_EXTRA = dict(VB=dict(r_E=(1.0, 2.0), r_A=(1.0, 2.0)), BB=dict(r_E=(1.0, 2.0), r_A=(1.0, 2.0)))


def draw(rng, var):
    from opt.nsga2 import BOUNDS
    b = dict(BOUNDS, **WIDER.get(var, {}))
    q = {k: float(rng.uniform(*v)) for k, v in b.items() if k not in ("w_t", "d_s")}
    q.update({k: float(rng.uniform(*v)) for k, v in dict(EXTRA, **WIDER_EXTRA.get(var, {})).items()})
    if var in MERGE:                              # one-magnet flat bars: the pole piece hangs on the outer bridges only;
        q["t_br"] = float(rng.uniform(1.0, 4.0))  # stress only labelled now; with stress as a filter 1-2.5 mm gave
                                                  # 0 of 180 000 (job 6748497), 3-4 mm 0 of 180 000 (job 6764218)
    if var in AIR:                                # Bar: no post B between bar and air arm (one barrier from the bar
        q.update(B=0.0, gB=float(rng.uniform(2.5, 5.0)))    # end to the outer bridge); a 3 mm post B short-circuits
                                                            # the bar (meshed MEC psi_m 0.3-4 -> 11-24 mWb without it)
    if "A" not in VARIANTS[var]:                  # arm not used: fixed dummy, no qA search (it may not fit)
        q.update(phiA=45.0, wA=2.0, tA=2.5)
    return q


def _merged(m):
    """one flat magnet across the d-axis from the upper half-pole magnet of a 90-deg layer: rectangle between its
    outer-end corners and their mirror images"""
    top = m[np.argsort(m[:, 1])[-2:]]                       # the two outer-end corners (largest y)
    top = top[np.argsort(top[:, 0])]
    return np.array([top[0], top[1], top[1] * [1, -1], top[0] * [1, -1]])


def pockets_of(g, layers, air="", merge="", owners=None):
    """pole pocket list of the kept layers (magnets + their end voids, both half poles)"""
    from opt.rotor_param import mirror
    res = []
    for low in (False, True):
        f = mirror if low else (lambda x: x)
        for k in layers:
            m = f(g["mag"][k])
            d = g["mdir"][k] * (np.array([1, -1]) if low else 1)
            if k in merge:                                   # one magnet per pole, magnetised along +d
                if not low:
                    mm = _merged(g["mag"][k])
                    res.append(("magnet", mm[:, 0] + 1j * mm[:, 1], 0.0))
                    owners is not None and owners.append(k)
                v = f(g["void"][k + "_out"][0])
                res.append(("void", v[:, 0] + 1j * v[:, 1], None))
                owners is not None and owners.append(k)
                continue
            if k in air:
                res.append(("void", m[:, 0] + 1j * m[:, 1], None))
                owners is not None and owners.append(k)
            else:
                res.append(("magnet", m[:, 0] + 1j * m[:, 1], float(np.arctan2(d[1], d[0]))))
                owners is not None and owners.append(k)
            for e in ("_in", "_out"):
                v = f(g["void"][k + e][0])
                res.append(("void", v[:, 0] + 1j * v[:, 1], None))
                owners is not None and owners.append(k)
    return res


def layer_gap(pk, owner):
    """smallest iron rib between pockets of different layers [mm]; -1 if they overlap"""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    from topo.core import _dense
    D = [_dense(p) for _, p, _ in pk]
    gap = np.inf
    for i in range(len(pk)):
        Pi = Path(np.c_[pk[i][1].real, pk[i][1].imag])
        Ti = cKDTree(np.c_[D[i].real, D[i].imag])
        for j in range(len(pk)):
            if owner[i] == owner[j] or j <= i:
                continue
            if Pi.contains_points(np.c_[D[j].real, D[j].imag]).any():
                return -1.0
            gap = min(gap, Ti.query(np.c_[D[j].real, D[j].imag])[0].min())
    return float(gap)


def sample_one(var, rng, stress=True):
    q = draw(rng, var)
    pk, meas = build_checked(q, var)
    w_t, d_s = float(rng.uniform(3.0, 4.9)), float(rng.uniform(0.0, 10.0))
    sig = None
    if stress:
        from opt.stress import rotor_stress
        from opt.evaluate import C
        from topo.core import R_R, R_I
        s = rotor_stress(pk, R_R, R_I, 4, C["n_mech"], h_pocket=0.1)
        sig = float(s["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"] / 1e6)
        if sig > ACCEPT * C["sigma_lim"] / 1e6:         # never with ACCEPT = inf
            raise ValueError("stress")
    return dict(q=q, w_t=w_t, d_s=d_s, pk=pk, meas=meas, sigma=sig)


def build_checked(q, var):
    """rotor_param geometry of variant var with the generic / fillet / rib checks; ValueError if not legal"""
    from opt import rotor_param as rp
    layers = VARIANTS[var]
    g = rp.build(q)                                               # ValueError if a magnet does not fit
    mg = MERGE.get(var, "")
    kept = {k + e: g["void"][k + e] for k in layers for e in ("_in", "_out") if not (k in mg and e == "_in")}
    if not all(bool(v[2]) for v in kept.values()):
        raise ValueError("fillet")
    if min(v[-1] for v in kept.values()) < 0.3:
        raise ValueError("end void")
    own = []
    pk = pockets_of(g, layers, AIR.get(var, ""), mg, own)
    for k in layers:                                              # the kept voids must stay in the upper half pole
        if k not in mg and g["void"][k + "_in"][0][:, 1].min() < -1e-6:
            raise ValueError("lowhalf")
    if len(layers) > 1:
        owner = ["V" if k == "V" else "U" for k in own]                                 # S and A form one layer
        if len(set(owner)) > 1 and layer_gap(pk, owner) < 1.5:                          # rp.checks rib_min
            raise ValueError("layers overlap / rib")
    viol, meas = checks_generic(pk)
    if max(viol.values()) > 0:
        raise ValueError("rules " + ",".join(k for k, v in viol.items() if v > 0))
    return pk, meas


def _worker(args):
    var, seed, n, outdir, max_try = args
    rng = np.random.default_rng(seed)
    ok, tried, why = 0, 0, {}
    while ok < n and tried < max_try:
        tried += 1
        try:
            r = sample_one(var, rng)
        except Exception as e:                                    # noqa: BLE001
            k = (type(e).__name__ + ": " + str(e))[:60]
            why[k] = why.get(k, 0) + 1
            continue
        key = f"{var}_{seed}_{ok:04d}"
        D = dict(key=key, family=var, layers=VARIANTS[var], params=r["q"], w_t=r["w_t"], d_s=r["d_s"],
                 pockets=to_json(r["pk"]), geom=r["meas"], sigma_ucl_MPa=r["sigma"])
        json.dump(D, open(join(outdir, "designs", key + ".json"), "w"), default=float)
        np.savez_compressed(join(outdir, "img", key + ".npz"), img=image(r["pk"], R_i=IMG_RI))
        ok += 1
    return var, ok, tried, why


def sample(outdir, n=2400, workers=1, per_task=25, max_factor=200, fams=None):
    from multiprocessing import Pool
    for d in ("designs", "img"):
        os.makedirs(join(outdir, d), exist_ok=True)
    fams = fams or list(SAMPLED)
    jobs = [(f, 1000 * i + t, per_task, outdir, per_task * max_factor) for i, f in enumerate(fams)
            for t in range(int(np.ceil(n / per_task)))]
    t0, stat = time.time(), {}
    with Pool(workers) as P:
        for var, ok, tried, why in P.imap_unordered(_worker, jobs):
            s = stat.setdefault(var, dict(ok=0, tried=0, why={}))
            s["ok"] += ok
            s["tried"] += tried
            for k, v in why.items():
                s["why"][k] = s["why"].get(k, 0) + v
    for f, s in stat.items():
        top = sorted(s["why"].items(), key=lambda kv: -kv[1])[:6]
        print(f"{f:4s} {s['ok']:6d} valid / {s['tried']:7d} tried ({100 * s['ok'] / max(s['tried'], 1):.1f} %)  rejected: {top}",
              flush=True)
    print(f"{time.time() - t0:.0f} s", flush=True)
    json.dump(stat, open(join(outdir, "sample_stats.json"), "w"), indent=1)


def probe(n=200, seed=0):
    """acceptance and timing per variant without writing anything"""
    rng = np.random.default_rng(seed)
    for var in VARIANTS:
        ok, why, sig, t0 = 0, {}, [], time.time()
        for _ in range(n):
            try:
                r = sample_one(var, rng)
                ok += 1
                sig.append(r["sigma"])
            except Exception as e:                                # noqa: BLE001
                k = (type(e).__name__ + ": " + str(e))[:60]
                why[k] = why.get(k, 0) + 1
        print(f"{var:3s} {ok}/{n} ok  sigma p50 {np.median(sig) if sig else np.nan:.0f}  {(time.time() - t0) / n:.2f} s/try  "
              f"{sorted(why.items(), key=lambda kv: -kv[1])[:5]}", flush=True)


def gallery(outdir, png, per=6):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from topo.core import R_R, from_json
    fams = list(VARIANTS)
    fig, ax = plt.subplots(len(fams), per, figsize=(2.2 * per, 2.2 * len(fams)))
    th = np.linspace(-np.radians(22.5), np.radians(22.5), 100)
    for i, f in enumerate(fams):
        fs = sorted(glob.glob(join(outdir, "designs", f + "_*.json")))[:per]
        for j in range(per):
            a = ax[i, j]
            a.set_aspect("equal"); a.axis("off")
            a.plot(R_R * np.cos(th), R_R * np.sin(th), "k-", lw=.6)
            if j >= len(fs):
                continue
            D = json.load(open(fs[j]))
            for k, p, ang in from_json(D["pockets"]):
                z = np.r_[p, p[:1]]
                a.fill(z.real, z.imag, color="tab:red" if k == "magnet" else "0.85", ec="k", lw=.3)
            a.set_xlim(35, 82); a.set_ylim(-32, 32)
            a.set_title(f"{LABEL.get(f, f)} {D.get('sigma_ucl_MPa') or 0:.0f} MPa", loc="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("outdir")
    s.add_argument("--n", type=int, default=2400)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--fams", nargs="*")
    p = sub.add_parser("probe")
    p.add_argument("--n", type=int, default=200)
    g = sub.add_parser("gallery")
    g.add_argument("outdir")
    g.add_argument("png")
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.outdir, a.n, a.workers, fams=a.fams)
    elif a.cmd == "probe":
        probe(a.n)
    else:
        gallery(a.outdir, a.png)
