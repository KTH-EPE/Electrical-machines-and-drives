# -*- coding: utf-8 -*-
"""
Open-circuit comparison HMEC (mec/hmec.py, Song/Jo/Kim 2021) vs meshed MEC (mec/pmsm_json.py) vs in-house FE
(opt/fem.py): air-gap B_r(theta), phase flux linkage psi_m, EMF harmonics, cogging torque, wall time.

All three in the same stator frame: slot centres from the model (MEC: (k + 1/2) tau_s; FE: coil-region centroids),
rotor d axis alpha. Cogging from the MEC: Maxwell stress in the middle gap row; FE: Arkkio (fe.torque); HMEC: air-gap
energy (paper eq. 29). Waveforms are aligned by the d-axis angle; signs of torque compared as they come.

    python -m mec.hmec_compare --designs v0 v2A v2B [--topo results/topo_v1 results/topo_v2 --per-family 1]
                               [--fe] [--nth 288] --out topo/out/hmec
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from os.path import join, dirname, abspath, basename, splitext

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, join(ROOT, "src"))

from mec.hmec import HMEC, stator_from_json, psi_m, MU0          # noqa: E402

V0_JSON = join(ROOT, "data", "machines", "ODYSSEV_Gmix_N33_11t8p_L116_NO25.json")
MACH = {"v0": V0_JSON, "v2A": join(ROOT, "data", "machines", "KTH_IPMSM_v2A.json"),
        "v2B": join(ROOT, "data", "machines", "KTH_IPMSM_v2B.json")}


def harmonics(y, nh=15):
    """amplitudes of the odd electrical harmonics of a waveform sampled over one electrical period"""
    Y = np.abs(np.fft.rfft(y)) * 2 / len(y)
    return Y[1:nh + 1]


# ============================================================================ meshed MEC
def mec_ref(holes, tooth=None, nth=288, hr=0.25e-3, hs=0.3e-3, n_psi=36, n_cog=24):
    from mec.pmsm_json import JsonPMSM
    from mec.homog import HomMBGRN
    t0 = time.time()
    M = JsonPMSM(V0_JSON, nth=nth, hr=hr, hs=hs, sub=4, holes=holes, tooth=tooth)
    zero = np.zeros((M.nlay, M.spp))
    rc = np.sqrt(M.re[:-1] * M.re[1:])
    gap_rows = np.where((rc > M.R_ro) & (rc < M.R_si))[0]
    gi = gap_rows[len(gap_rows) // 2]
    r_g = rc[gi]
    th = (np.arange(M.nth) + 0.5) * M.dth

    def solve(sh, a0=None):
        m = HomMBGRN(M.problem(sh, zero))
        s = m.solve(a0=a0)
        bx, by = m.B(s["a"])
        bx, by = bx.reshape(len(M.re) - 1, M.nth), by.reshape(len(M.re) - 1, M.nth)
        lam = M.flux_operator(m) @ s["a"]
        Tq = 2 * M.p * M.la * r_g ** 2 / MU0 * np.sum(by[gi] * bx[gi]) * M.dth
        return dict(Br=by[gi].copy(), Bt=bx[gi].copy(), lam=np.asarray(lam).ravel(), T=Tq, a=s["a"])
    # flux linkage over one pole (anti-periodic -> one electrical period)
    st_psi = M.nth // n_psi
    lam, a = [], None
    B0 = None
    for k in range(n_psi):
        r = solve(k * st_psi, a)
        a = r["a"]
        lam.append(r["lam"])
        if k == 0:
            B0 = r["Br"]
    lam = np.array(lam)
    t_psi = time.time() - t0
    # cogging over one slot pitch
    cps = M.nth // M.spp
    st_c = max(cps // n_cog, 1)
    sh_c = np.arange(0, cps + 1, st_c)
    Tc, a = [], None
    for sh in sh_c:
        r = solve(int(sh), a)
        a = r["a"]
        Tc.append(r["T"])
    lam_full = np.r_[lam, -lam]
    return dict(theta=th, alpha0=M.tau / 2, Br0=B0, r_g=r_g,
                alpha_psi=M.tau / 2 + np.arange(n_psi) * st_psi * M.dth, lam=lam, psi_m=psi_m(lam),
                emf_h=harmonics(lam_full[:, 0]),
                alpha_cog=M.tau / 2 + sh_c * M.dth, T_cog=np.array(Tc), t_psi=t_psi, t=time.time() - t0,
                slot0=np.pi / M.Zs, nth=nth)


# ============================================================================ in-house FE
def fe_ref(pk_mm, w_t=None, d_s=0.0, n_psi=36, n_cog=24):
    """pk_mm: topo pocket list [mm] (topo.core convention)"""
    from opt.evaluate import _fe, C, stator_props
    t0 = time.time()
    w_t = C["w_t0"] if w_t is None else w_t
    G, _ = stator_props(w_t, d_s)
    G, fe, dq = _fe(pk_mm, G)
    geo = fe.geo
    p = geo.p
    # slot centres from the coil regions (stator mesh, conductor elements)
    stm = geo.stator
    P = stm.nodes[stm.tris].mean(1)
    ang = np.arctan2(P[:, 1], P[:, 0])
    ncoil = int(stm.cond.max()) + 1
    cang = []
    for k in range(ncoil):
        m = stm.cond == k
        cang.append(np.angle(np.mean(np.exp(1j * ang[m]))) if m.any() else np.nan)
    cang = np.sort(np.mod(np.array(cang), 2 * np.pi))
    Zs = geo.info["Zs"]
    ts = 2 * np.pi / Zs
    slot0 = float(np.angle(np.mean(np.exp(1j * Zs * cang))) / Zs) % ts
    i0 = np.zeros(3)

    def solve(phi):
        sol = fe.solve(phi, i0, None)
        lam = fe.stator_flux_full(sol["A"])
        T = fe.torque(sol)
        nT = len(fe.tri_fix)
        Pb = fe.P_band.mean(1)
        thb = np.arctan2(Pb[:, 1], Pb[:, 0])
        Bx, By = sol["Bx"][nT:], sol["By"][nT:]
        Br = Bx * np.cos(thb) + By * np.sin(thb)
        return lam, T, thb, Br
    tau = np.pi / p
    lam, B0, th0 = [], None, None
    for k in range(n_psi):
        a = k * tau / n_psi
        l, T, thb, Br = solve(a - geo.d0 + 0.0)
        lam.append(l)
        if k == 0:
            o = np.argsort(np.mod(thb, 2 * tau))
            th0, B0 = np.mod(thb, 2 * tau)[o], Br[o]
    lam = np.array(lam)
    t_psi = time.time() - t0
    a_c = np.linspace(0, ts, n_cog + 1)
    Tc = [solve(a - geo.d0)[1] for a in a_c]
    lam_full = np.r_[lam, -lam]
    # rotor d axis (mech) of pole 0 at alpha = phi + d0 (opt.dq.positions)
    return dict(theta=th0, alpha0=0.0, Br0=B0, alpha_psi=np.arange(n_psi) * tau / n_psi, lam=lam, psi_m=psi_m(lam),
                emf_h=harmonics(lam_full[:, 0]), alpha_cog=a_c, T_cog=np.array(Tc), t_psi=t_psi,
                t=time.time() - t0, slot0=slot0)


# ============================================================================ HMEC in a given frame
def hmec_run(holes_m, slot0, alpha0, alpha_psi, alpha_cog, theta, path=V0_JSON):
    st = stator_from_json(path)
    st.slot0 = slot0
    t0 = time.time()
    h = HMEC(holes_m, st)
    lam = h.flux_linkage(alpha_psi)
    T = h.cogging(alpha_cog)
    t = time.time() - t0
    lam_full = np.r_[lam, -lam]
    return dict(Br0=h.B(theta, alpha0), lam=lam, psi_m=psi_m(lam), emf_h=harmonics(lam_full[:, 0]), T_cog=T, t=t,
                Bn={int(k): float(v) for k, v in h.Bn.items()}, Gmin=h.Gmin, kc=h.kc, circuit=h.c.info), h


# ============================================================================ designs
def designs(names, topo=(), per_family=1, freeform=()):
    from mec.pmsm_json import JsonPMSM
    out = []
    for n in names:
        if n == "v0":
            M = JsonPMSM(V0_JSON, nth=144, hr=0.5e-3, hs=0.5e-3)
            pk = [(k, np.asarray(p) * 1e3, a) for k, p, a in M.holes]
            out.append((n, dict(pk=pk, w_t=None, d_s=0.0, v0=True), "pk"))
        else:
            from mec.opt_bridge import pockets_m
            x = json.load(open(join(ROOT, "opt", "designs", f"KTH_IPMSM_{n}.json")))["x"]
            holes, _ = pockets_m(x)
            pk = [(k, np.asarray(p) * 1e3, a) for k, p, a in holes]
            out.append((n, dict(pk=pk, w_t=x["w_t"], d_s=x["d_s"]), "pk"))
    for run in topo:
        fs = sorted(glob.glob(join(run, "designs", "*.json")))
        seen = {}
        for f in fs:
            key = splitext(basename(f))[0]
            d = json.load(open(f))
            fam = d.get("family", key.rsplit("_", 1)[0])
            if seen.get(fam, 0) >= per_family:
                continue
            seen[fam] = seen.get(fam, 0) + 1
            out.append((f"{basename(run)}:{key}", d, "topo"))
    for f in freeform:
        d = json.load(open(f))
        out.append((f"F:{splitext(basename(f))[0]}", d, "topo"))
    return out


def _topo_holes(d):
    from topo.core import from_json, holes_m
    pk = from_json(d["pockets"] if "pockets" in d else d["pk"])
    return pk, holes_m(pk), (d.get("w_t"), d.get("d_s", 0.0))


def plot(name, R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for k, (lab, st) in enumerate([("meshed MEC", "-"), ("FE", "-"), ("HMEC", "--")]):
        r = R.get(lab)
        if r is None:
            continue
        th = r["theta_plot"]
        ax[0].plot(np.degrees(th), r["Br0"], st, lw=1, label=lab)
        ax[1].plot(np.degrees(r["alpha_psi_plot"]), r["lam"][:, 0] * 1e3, st, label=lab)
        ax[2].plot(np.degrees(r["alpha_cog_plot"]), r["T_cog"], st, label=lab)
    ax[0].set(xlabel="stator angle - rotor d axis [deg mech]", ylabel="B_r gap [T]", xlim=(-22.5, 67.5))
    ax[1].set(xlabel="rotor position [deg mech]", ylabel="psi_A [mWb]")
    ax[2].set(xlabel="rotor position within a slot pitch [deg mech]", ylabel="cogging torque [Nm]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(join(out, f"{name.replace(':', '_')}.png"), dpi=110)
    plt.close(fig)


def run_one(name, src, kind, args):
    from opt.evaluate import C
    if kind == "topo":
        pk, holes, (w_t, d_s) = _topo_holes(src)
    else:
        pk, w_t, d_s = src["pk"], src["w_t"], src["d_s"]
        holes = [(k, np.asarray(p) * 1e-3, a) for k, p, a in pk]
    tooth = None if (kind != "topo" and src.get("v0")) else ((w_t or C["w_t0"]) * 1e-3, (d_s or 0.0) * 1e-3)
    R = {}
    if args.mec:
        r = mec_ref(holes, tooth, nth=args.nth)
        h, H = hmec_run(holes, r["slot0"], r["alpha0"], r["alpha_psi"], r["alpha_cog"], r["theta"])
        r["theta_plot"] = r["theta"] - r["alpha0"]
        r["alpha_psi_plot"] = r["alpha_psi"] - r["alpha0"]
        r["alpha_cog_plot"] = r["alpha_cog"] - r["alpha0"]
        h.update(theta_plot=r["theta_plot"], alpha_psi_plot=r["alpha_psi_plot"], alpha_cog_plot=r["alpha_cog_plot"])
        R["meshed MEC"], R["HMEC"] = r, h
    if args.fe:
        f = fe_ref(pk, w_t=w_t, d_s=d_s or 0.0)
        f.update(theta_plot=f["theta"] - f["alpha0"], alpha_psi_plot=f["alpha_psi"], alpha_cog_plot=f["alpha_cog"])
        R["FE"] = f
        h2, _ = hmec_run(holes, f["slot0"], f["alpha0"], f["alpha_psi"], f["alpha_cog"], f["theta"])
        h2.update(theta_plot=f["theta_plot"], alpha_psi_plot=f["alpha_psi_plot"], alpha_cog_plot=f["alpha_cog_plot"])
        R["HMEC (FE frame)"] = h2
        if "HMEC" not in R:
            R["HMEC"] = h2
    return R


def table_row(name, R):
    row = dict(design=name)
    for lab, key in (("FE", "fe"), ("meshed MEC", "mec"), ("HMEC", "hmec")):
        r = R.get(lab)
        if r is None:
            continue
        row[f"psi_m_{key}"] = r["psi_m"] * 1e3
        h = r["emf_h"]
        row[f"thd_{key}"] = float(np.sqrt(np.sum(h[2::2][:7] ** 2)) / h[0] * 100) if h[0] > 0 else np.nan
        row[f"cog_pp_{key}"] = float(np.max(r["T_cog"]) - np.min(r["T_cog"]))
        row[f"t_{key}"] = r["t"]
        Br = np.asarray(r["Br0"])
        row[f"Bpk_{key}"] = float(np.percentile(np.abs(Br), 98))
    if "HMEC" in R:
        row["circuit"] = R["HMEC"]["circuit"]
        row["Bn_hmec"] = R["HMEC"]["Bn"]
        row["Gmin"] = R["HMEC"]["Gmin"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="*", default=["v0", "v2A", "v2B"])
    ap.add_argument("--topo", nargs="*", default=[])
    ap.add_argument("--freeform", nargs="*", default=[])
    ap.add_argument("--per-family", type=int, default=1)
    ap.add_argument("--fe", action="store_true")
    ap.add_argument("--no-mec", dest="mec", action="store_false")
    ap.add_argument("--nth", type=int, default=288)
    ap.add_argument("--out", default=join(ROOT, "topo", "out", "hmec"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = designs(a.designs, a.topo, a.per_family, a.freeform)
    rows = []
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for row in pool.imap_unordered(_job, [(j, a) for j in jobs]):
                rows.append(row)
                print(json.dumps(row, default=float), flush=True)
                json.dump(rows, open(join(a.out, "summary.json"), "w"), indent=1, default=float)
    else:
        for j in jobs:
            row = _job((j, a))
            rows.append(row)
            print(json.dumps(row, default=float), flush=True)
            json.dump(rows, open(join(a.out, "summary.json"), "w"), indent=1, default=float)


def _job(arg):
    (name, src, kind), a = arg
    t0 = time.time()
    try:
        R = run_one(name, src, kind, a)
    except Exception as e:                                        # noqa: BLE001
        import traceback
        traceback.print_exc()
        return dict(design=name, error=repr(e))
    plot(name, R, a.out)
    row = table_row(name, R)
    row["wall_s"] = time.time() - t0
    np.savez_compressed(join(a.out, f"{name.replace(':', '_')}.npz"),
                        **{f"{lab.replace(' ', '_')}__{k}": np.asarray(v) for lab, r in R.items() for k, v in r.items()
                           if isinstance(v, (np.ndarray, list, float, int)) and k != "a"})
    return row


if __name__ == "__main__":
    main()
