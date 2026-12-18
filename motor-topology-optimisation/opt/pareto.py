# -*- coding: utf-8 -*-
"""
Summary of an optimisation run: all evaluations (evals/*.json) -> evals.csv, feasible Pareto front -> pareto.csv,
pareto.png (L vs magnet mass, coloured by KPI efficiency) and the rotor outlines of the front (pareto_rotors.png).
python -m opt.pareto results/<run>
"""
from __future__ import annotations

import json
import os
import sys
from glob import glob
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd

sys.path.insert(0, dirname(dirname(abspath(__file__))))


def load(folder):
    rows = []
    for f in glob(join(folder, "evals", "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        r = dict(key=os.path.basename(f)[:-5], L=d["f"][0], m_mag=d["f"][1], cv=d["cv"], t=d.get("t"))
        r.update({"x_" + k: v for k, v in d["x"].items()})
        info = d.get("info") or {}
        for k in ("Nt", "a", "I_lim", "n_b", "T_max", "t_acc", "J_rated", "eta_kpi", "m_em", "J_em", "T_req"):
            r[k] = info.get(k)
        dm = info.get("demag") or {}
        for k in ("negId", "mtpa", "sc", "frac", "I_ch"):
            r["demag_" + k] = dm.get(k)
        sec = d.get("sec") or {}
        r["sigma_MPa"] = sec.get("sigma_ucl_MPa")
        r["magnet_area_mm2"] = sec.get("magnet_area_mm2")
        st = sec.get("stator") or {}
        r["yoke_mm"], r["A_coil_mm2"] = st.get("yoke_mm"), st.get("A_coil_mm2")
        if "psi_d" in sec:
            Id = np.array(sec["Id"]); k0 = int(np.argmin(abs(Id)))
            r["psi_m_ref"] = np.array(sec["psi_d"])[0][k0]
        for k, v in (info.get("viol") or {}).items():
            r["viol_" + k] = v
        r["error"] = d.get("error")
        rows.append(r)
    return pd.DataFrame(rows)


def pareto(df):
    f = df[df.cv == 0].sort_values(["L", "m_mag"])
    keep, best = [], np.inf
    for i, r in f.iterrows():
        if r.m_mag < best - 1e-9:
            keep.append(i)
            best = r.m_mag
    return f.loc[keep]


def main(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from opt import rotor_param as rp
    df = load(folder)
    df.to_csv(join(folder, "evals.csv"), index=False)
    P = pareto(df)
    P.to_csv(join(folder, "pareto.csv"), index=False)
    print(f"{len(df)} evaluations, {int((df.cv == 0).sum())} feasible, {len(P)} on the Pareto front")
    if len(P):
        print(P[["L", "m_mag", "Nt", "a", "I_lim", "n_b", "t_acc", "J_rated", "eta_kpi", "sigma_MPa",
                 "x_w_t", "x_d_s", "yoke_mm", "demag_negId", "demag_mtpa", "demag_sc"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fig, ax = plt.subplots(figsize=(7, 5))
    feas = df[df.cv == 0]
    ax.scatter(df[df.cv > 0].L.clip(upper=300), df[df.cv > 0].m_mag.clip(upper=5), s=6, c="0.8", label="infeasible")
    sc = ax.scatter(feas.L, feas.m_mag, s=12, c=feas.eta_kpi * 100, cmap="viridis", label="feasible")
    ax.plot(P.L, P.m_mag, "k.-", lw=1, label="Pareto front")
    ax.set_xlabel("stack length L [mm]"); ax.set_ylabel("magnet mass [kg]"); ax.grid(alpha=.3); ax.legend()
    if len(feas):
        plt.colorbar(sc, label="KPI-12 efficiency [%] (k_fe 1.7)")
    fig.savefig(join(folder, "pareto.png"), dpi=130, bbox_inches="tight")
    if len(P):
        n = min(len(P), 6)
        sel = P.iloc[np.linspace(0, len(P) - 1, n).astype(int)]
        fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 5))
        for a, (_, r) in zip(np.atleast_1d(axs), sel.iterrows()):
            x = {k[2:]: r[k] for k in r.index if k.startswith("x_") and k not in ("x_w_t", "x_d_s")}
            for kind, poly, ang in rp.pockets(rp.build(x)):
                q = np.r_[poly, poly[:1]]
                a.fill(q.real, q.imag, color="C3" if kind == "magnet" else "w", ec="k", lw=0.5)
            t = np.linspace(-np.pi / 8, np.pi / 8, 100)
            a.plot(80.898 * np.cos(t), 80.898 * np.sin(t), "k", lw=0.8)
            a.set_aspect("equal"); a.set_xlim(45, 82); a.axis("off")
            a.set_title(f"L {r.L:.0f} mm, {r.m_mag:.2f} kg\nNt {r.Nt:.0f}/a {r.a:.0f}, I {r.I_lim:.0f} A", fontsize=9)
        fig.savefig(join(folder, "pareto_rotors.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
