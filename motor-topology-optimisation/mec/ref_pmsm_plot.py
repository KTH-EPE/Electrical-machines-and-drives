# -*- coding: utf-8 -*-
"""Figure: MBGRN (one or more grids) against FEMM on the Ref_PMSM (Id, Iq) map.
python -m mec.ref_pmsm_plot mec/ref_pmsm_coarse.csv mec/ref_pmsm_medium.csv --out mec/ref_pmsm_vs_femm.png"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = []
    for c in a.csv:
        R = pd.read_csv(c)
        try:
            s = json.load(open(c[:-4] + ".json"))
            lab = f"MBGRN {s['unknowns'] // 1000}k unknowns, {s['t_per_solve_s']:.1f} s/solve"
        except Exception:
            lab = c
        runs.append((R, lab))
    R0 = runs[0][0]
    Iq = np.sort(R0.Iq.unique())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(Iq)))
    for k, (c, fc, sc, unit) in enumerate((("psi_d", "psi_d_femm", 1e3, "psi_d [mWb]"), ("psi_q", "psi_q_femm", 1e3, "psi_q [mWb]"),
                                           ("T_dq", "T_dq_femm", 1.0, "T_dq [Nm]"))):
        A = ax[k]
        for q, col in zip(Iq, cols):
            f = R0[R0.Iq == q].sort_values("Id")
            A.plot(f.Id, f[fc] * sc, "o", color=col, mfc="none", ms=6, label=f"FEMM Iq {q:.0f} A" if k == 0 else None)
            for (R, lab), st in zip(runs, ("-", "--", ":")):
                g = R[R.Iq == q].sort_values("Id")
                A.plot(g.Id, g[c] * sc, st, color=col, lw=1.2)
        A.set_xlabel("Id [A pk]")
        A.set_ylabel(unit)
        A.grid(alpha=0.3)
    for (R, lab), st in zip(runs, ("-", "--", ":")):
        ax[2].plot([], [], st, color="k", label=lab)
    ax[2].plot([], [], "o", mfc="none", color="k", label="FEMM (pyleecan, 36 positions)")
    ax[2].legend(fontsize=8, loc="upper left")
    ax[0].legend(fontsize=7, ncol=2)
    fig.suptitle("LCA_REE_PMSM / Ref_PMSM: mesh-based reluctance network (polar, rasterised geometry) vs FEMM", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)


if __name__ == "__main__":
    main()
