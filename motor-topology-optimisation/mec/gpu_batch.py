# -*- coding: utf-8 -*-
"""
CPU side of the GPU meshed MEC (mec/gpu_solver.py): prepare a batch file for one design, collect psi_d, psi_q, T.

  prepare (CPU node, emforge: pyleecan JSON -> JsonPMSM, open-circuit calibration, per-shift material arrays)
    python -m mec.gpu_batch prepare <json> batch.npz --nth 144 --hr 0.5 --hs 0.5 [--Id=-500,... --Iq 5,...] [--npos N]
  solve (GPU node: only numpy + torch)
    python -m mec.gpu_solver batch.npz out.npz --backend torch --device cuda
  collect (any node: Park transform per item, mean over the rotor positions)
    python -m mec.gpu_batch collect batch.npz out.npz map.csv

Items = (operating point, rotor position); all items of one file share the grid of the design.
"""
from __future__ import annotations

import argparse
import sys
import time
from os.path import dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

ID_DEF = "-500,-437.5,-375,-312.5,-250,-187.5,-125,-62.5,0"
IQ_DEF = "5,62.5,125,187.5,250,312.5,375,437.5,500,562.5"


def _steel(B):
    """BHCurve -> PPoly breakpoints / coefficients of nu(b^2) and the air-line constants"""
    return np.asarray(B._nu.x), np.asarray(B._nu.c), np.array([B._b2max, B.B_tab[-1], B.H_tab[-1]])


def prepare(json_path, out, nth=144, hr=0.5e-3, hs=0.5e-3, sub=4, Id=None, Iq=None, npos=None, tooth=None,
            verbose=True):
    from mec.pmsm_json import JsonPMSM
    from mec.homog import HomMBGRN
    from mec.mbgrn import NU0
    t0 = time.time()
    M = JsonPMSM(json_path, nth, hr, hs, sub, tooth=tooth)
    psi_m = M.calibrate(verbose=verbose)
    shifts = M.shifts(npos)
    P0 = M.problem(0, np.zeros((M.nlay, M.spp)))
    m0 = HomMBGRN(P0)
    met = P0.metric(*[z.ravel() for z in np.meshgrid(np.arange(P0.ny), np.arange(P0.nx), indexing="ij")])
    g = {f"g_{k}": met[k0].reshape(P0.ny, P0.nx) for k, k0 in
         (("hx", "hx"), ("hy", "hy"), ("lx", "lx"), ("ly", "ly"), ("area", "area"), ("wx", "wx"),
          ("wlo", "wy_lo"), ("whi", "wy_hi"))}
    g.update(g_la=P0.la, g_s_wrap=-1.0 if P0.anti else 1.0, g_nupm=NU0 / P0.mur_pm)
    sh = {k: [] for k in ("f", "nx", "ny", "mun", "brx", "bry")}
    for s in shifts:
        P = M.problem(s, np.zeros((M.nlay, M.spp)))
        for k, A in (("f", P.f), ("nx", P.nx_), ("ny", P.ny_), ("mun", P.mu_n), ("brx", P.Brx), ("bry", P.Bry)):
            sh[k].append(A)
    # flux-linkage weights incl. the factor: psi_abc = Wt . cell-mean A
    ar, la_ = M.layer_area()
    Wt = np.einsum("lzij,ij,lz,lzp->pij", M.wl, ar, 1 / la_, M.wind)
    Wt = -(2 * M.p / M.npcp * M.la) * Wt
    Id = [float(x) for x in (Id or ID_DEF).split(",")]
    Iq = [float(x) for x in (Iq or IQ_DEF).split(",")]
    items = []
    for iq in Iq:
        for idd in Id:
            for k, s in enumerate(shifts):
                te = M.theta_e(s)
                i_abc = np.array([idd * np.cos(te - q) - iq * np.sin(te - q) for q in (0, 2 * np.pi / 3, -2 * np.pi / 3)])
                if M.seq < 0:
                    i_abc = i_abc[[0, 2, 1]]
                items.append((idd, iq, k, te, M.layer_J(i_abc)))
    sr, ss = _steel(M.iron_r), _steel(M.iron_s)
    np.savez_compressed(
        out, **g, **{f"sh_{k}": np.array(v) for k, v in sh.items()}, wl=M.wl, st=M.st_cells.astype(float), Wt=Wt,
        sr_x=sr[0], sr_c=sr[1], sr_lim=sr[2], ss_x=ss[0], ss_c=ss[1], ss_lim=ss[2],
        item_Id=np.array([i[0] for i in items]), item_Iq=np.array([i[1] for i in items]),
        item_shift=np.array([i[2] for i in items]), item_te=np.array([i[3] for i in items]),
        item_Jl=np.array([i[4] for i in items]), seq=M.seq, p=M.p, psi_m=psi_m, name=M.name,
        n_unknowns=m0.V.n)
    if verbose:
        print(f"{M.name}: grid {P0.nx} x {P0.ny}, {m0.V.n} unknowns, {len(shifts)} positions, {len(items)} items, "
              f"prepare {time.time() - t0:.1f} s -> {out}", flush=True)
    return out


def park_rows(te, seq):
    q = 2 * np.pi / 3
    c = 2 / 3 * np.array([np.cos(te), np.cos(te - q), np.cos(te + q)])
    s = -2 / 3 * np.array([np.sin(te), np.sin(te - q), np.sin(te + q)])
    if seq < 0:
        c, s = c[[0, 2, 1]], s[[0, 2, 1]]
    return c, s


def collect(batch, res, out_csv=None):
    """per item psi_abc -> Park -> mean over the rotor positions; numpy only (runs in the GPU job too)"""
    D, R = np.load(batch), np.load(res)
    psi, seq, p = R["psi"], int(D["seq"]), int(D["p"])
    keys, acc = [], {}
    for i in range(len(psi)):
        c, s = park_rows(D["item_te"][i], seq)
        k = (float(D["item_Id"][i]), float(D["item_Iq"][i]))
        if k not in acc:
            keys.append(k)
            acc[k] = [[], [], 0.0, 0]
        acc[k][0].append(c @ psi[i])
        acc[k][1].append(s @ psi[i])
        acc[k][2] = max(acc[k][2], float(R["res"][i]))
        acc[k][3] += int(R["its"][i])
    cols = ["Id", "Iq", "psi_d", "psi_q", "T_dq", "res", "newton", "psi_m_calib", "t_solve_total"]
    rows = []
    for (idd, iq) in keys:
        pd_, pq_ = float(np.mean(acc[(idd, iq)][0])), float(np.mean(acc[(idd, iq)][1]))
        rows.append([idd, iq, pd_, pq_, 1.5 * p * (pd_ * iq - pq_ * idd), acc[(idd, iq)][2], acc[(idd, iq)][3],
                     float(D["psi_m"]), float(R["t"])])
    rows = np.array(rows)
    if out_csv:
        np.savetxt(out_csv, rows, delimiter=",", header=",".join(cols), comments="", fmt="%.10g")
    return cols, rows


def compare(csv_gpu, csv_cpu):
    """batched result vs the CPU solver (same grid): max differences in psi and torque"""
    g = np.genfromtxt(csv_gpu, delimiter=",", names=True)
    c = np.genfromtxt(csv_cpu, delimiter=",", names=True)
    idx = {(round(float(a), 6), round(float(b), 6)): k for k, (a, b) in enumerate(zip(c["Id"], c["Iq"]))}
    m = [(k, idx[(round(float(a), 6), round(float(b), 6))]) for k, (a, b) in enumerate(zip(g["Id"], g["Iq"]))
         if (round(float(a), 6), round(float(b), 6)) in idx]
    gi, ci = np.array([x[0] for x in m]), np.array([x[1] for x in m])
    dpsi = max(np.abs(g["psi_d"][gi] - c["psi_d"][ci]).max(), np.abs(g["psi_q"][gi] - c["psi_q"][ci]).max())
    dT = np.abs(g["T_dq"][gi] - c["T_dq"][ci])
    print(f"{len(m)} common points: max |d psi| {dpsi * 1e6:.3f} uWb, max |d T| {dT.max():.2e} Nm; "
          f"CPU solver time {c['t'][ci].sum():.0f} s (sum over points, one core)")
    return dpsi, dT.max()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("json")
    a.add_argument("out")
    a.add_argument("--nth", type=int, default=144)
    a.add_argument("--hr", type=float, default=0.5)
    a.add_argument("--hs", type=float, default=0.5)
    a.add_argument("--sub", type=int, default=4)
    a.add_argument("--Id", default=None)
    a.add_argument("--Iq", default=None)
    a.add_argument("--npos", type=int, default=None)
    c = sub.add_parser("collect")
    c.add_argument("batch")
    c.add_argument("res")
    c.add_argument("csv")
    m = sub.add_parser("compare")
    m.add_argument("csv_gpu")
    m.add_argument("csv_cpu")
    x = ap.parse_args()
    if x.cmd == "compare":
        return compare(x.csv_gpu, x.csv_cpu)
    if x.cmd == "prepare":
        prepare(x.json, x.out, x.nth, x.hr * 1e-3, x.hs * 1e-3, x.sub, x.Id, x.Iq, x.npos)
    else:
        cols, rows = collect(x.batch, x.res, x.csv)
        print(f"{len(rows)} points -> {x.csv}; T_dq {rows[:, 4].min():.1f} ... {rows[:, 4].max():.1f} Nm, "
              f"max |r| {rows[:, 5].max():.1e}")


if __name__ == "__main__":
    main()
