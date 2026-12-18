# -*- coding: utf-8 -*-
"""
Implicit-differentiation (adjoint) check: d(psi_d, psi_q, T_dq)/d(rotor iron fraction) from HomMBGRN.grad_f against
central finite differences, and a sensitivity map of the rotor (the gradient a topology optimiser or a VAE decoder would get).

python -m mec.grad_check [--nth 144 --hr 0.5 --hs 0.5 --sub 4 --Id -400 --Iq 400 --eps 1e-5]
The model is strongly nonlinear in f (B_fe^2 ~ 1/f^2 in partial cells): eps 1e-3 gives up to 40 % FD error, 1e-5 agrees.
f = 1 cells can only be perturbed one-sided (O(eps) error). Empty cells (f = 0) have zero sensitivity in this model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
sys.path.insert(0, dirname(HERE))

from mec.ref_pmsm import RefPMSM, steel_no30, R_RI      # noqa: E402


def pick_cells(M, g):
    """a few rotor cells (row, col in rotor frame) with the largest |g|: partial, full iron, empty (air / magnet)"""
    f = M.f0[M.rotor_rows]
    rad = np.sqrt(M.re[:-1] * M.re[1:])[M.rotor_rows]
    rot = (rad >= R_RI)[:, None] & np.ones_like(f, bool)
    out = {}
    for name, mask in (("partial", (f > 0) & (f < 1)), ("iron", f == 1), ("empty", f == 0)):
        m = mask & rot
        if not m.any():
            continue
        idx = np.argsort(np.where(m, np.abs(g), -1).ravel())[::-1][:2]
        for j, k in enumerate(idx):
            out[f"{name}{j}"] = np.unravel_index(k, f.shape)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nth", type=int, default=144)
    ap.add_argument("--hr", type=float, default=0.5)
    ap.add_argument("--hs", type=float, default=0.5)
    ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--Id", type=float, default=-400.0)
    ap.add_argument("--Iq", type=float, default=400.0)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--out", default=join(HERE, "grad_check"))
    a = ap.parse_args()
    M = RefPMSM(a.nth, a.hr * 1e-3, a.hs * 1e-3, iron=steel_no30(), sub=a.sub)
    M.calibrate(verbose=False)
    f0 = M.f0[M.rotor_rows].copy()
    t0 = time.time()
    r, a0 = M.point(a.Id, a.Iq, f_rotor=f0, grad=True)
    t_adj = time.time() - t0
    t0 = time.time()
    M.point(a.Id, a.Iq, f_rotor=f0)
    t_fwd = time.time() - t0
    print(f"forward {t_fwd:.1f} s, forward + adjoint {t_adj:.1f} s; psi_d {r['psi_d']*1e3:.3f} mWb psi_q {r['psi_q']*1e3:.3f} T {r['T_dq']:.2f} Nm")
    rows = []
    for name, (i, j) in pick_cells(M, r["g_T"]).items():
        fd = {}
        e = a.eps
        lo, hi = max(f0[i, j] - e, 0.0), min(f0[i, j] + e, 1.0)
        vals = []
        for v in (lo, hi):
            f = f0.copy()
            f[i, j] = v
            rr, _ = M.point(a.Id, a.Iq, a0=a0, f_rotor=f)
            vals.append(rr)
        for k, gk in (("psi_d", "g_psi_d"), ("psi_q", "g_psi_q"), ("T_dq", "g_T")):
            fd[k] = (vals[1][k] - vals[0][k]) / (hi - lo)
            rows.append(dict(cell=name, row=int(i), col=int(j), f=float(f0[i, j]), out=k, adjoint=float(r[gk][i, j]),
                             fd=float(fd[k]), rel_err=float(abs(r[gk][i, j] - fd[k]) / max(abs(fd[k]), 1e-30))))
            print(f"  {name:9s} f={f0[i, j]:.3f} d{k}/df: adjoint {r[gk][i, j]: .6e}  FD {fd[k]: .6e}  rel err {rows[-1]['rel_err']:.1e}", flush=True)
    json.dump(dict(grid=dict(nth=a.nth, hr=a.hr, hs=a.hs, sub=a.sub), point=[a.Id, a.Iq], t_forward_s=t_fwd,
                   t_forward_adjoint_s=t_adj, rows=rows), open(a.out + ".json", "w"), indent=1)
    figure(M, r, a.out + ".png", a)


def figure(M, r, path, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rr = M.rotor_rows
    th = np.r_[0, np.cumsum(np.full(M.nth, M.dth))]
    TH, R = np.meshgrid(th, M.re[rr[0]:rr[-1] + 2])
    X, Y = R * np.cos(TH) * 1e3, R * np.sin(TH) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
    ax[0].pcolormesh(X, Y, M.f0[rr], cmap="Greys", vmin=0, vmax=1, shading="flat")
    ax[0].set_title("rotor iron fraction f (partial cells)", fontsize=10)
    g = r["g_T"] * 1e3
    lim = np.percentile(np.abs(g), 99.5)
    pc = ax[1].pcolormesh(X, Y, g, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat")
    fig.colorbar(pc, ax=ax[1], label="dT/df [mNm per cell]")
    ax[1].set_title(f"adjoint sensitivity of T_dq at Id {a.Id:.0f} A, Iq {a.Iq:.0f} A", fontsize=10)
    for A in ax:
        A.set_aspect("equal")
        A.set_xlim(26, 68)
        A.set_ylim(0, 48)
        A.set_xlabel("x [mm]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    main()
