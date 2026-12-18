# -*- coding: utf-8 -*-
"""
Test of mec/mbgrn.py on the flat linear PM machine (FLPM) of Diab et al. (CES TEMS 7(1) 2023, Fig. 8, Table I):
pole pitch 60 mm, PM 55 x 10 mm (Br 1.2 T, mur 1), air gap 1 mm, moving back iron 10 mm, stator 30 mm with three
10 x 20 mm open slots per pole, active length 1 m, one pole with anti-periodic x boundaries, flux-parallel y boundaries.

1. linear iron (mur 7500), as in the paper: MBGRN (0.5 mm, = their mesh M1) and the reference FE against FLUX2D
   (open circuit y = 20.75 / 20.25 mm, armature reaction y = 20.75 mm; data from the authors' MATLAB code, mec/ref).
   Armature reaction as in their code: slots 1 / 2 / 3 = +0.5 / +1 / +0.5 x J (J 5 A/mm2); By is odd about the
   magnet centre, i.e. a q-axis field.
2. saturation: iron = NO25 B-H (ODYSSEV lamination, Kf 0.95), open circuit and q-axis load (same pattern, J 10 A/mm2);
   MBGRN at 1.0 / 0.5 / 0.25 mm against the FE at 0.125 mm: air-gap By fundamental, By error along the gap,
   thrust (Maxwell stress), coil flux linkage, Newton iterations and time.

python -m mec.flpm_test [--fig mec/flpm_test.png]
"""
from __future__ import annotations

import argparse
import json
import sys
from os.path import join, dirname, abspath

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)

from mec.mbgrn import Problem, MBGRN, FE, MU0      # noqa: E402

TP, TM, HM, E, HST, HS, HMBI, WS, TS = 60e-3, 55e-3, 10e-3, 1e-3, 30e-3, 20e-3, 10e-3, 10e-3, 20e-3
SLOTS = ((5e-3, 15e-3), (25e-3, 35e-3), (45e-3, 55e-3))


def flpm(h=0.5e-3, Br=1.2, J=(0.0, 0.0, 0.0), iron=None):
    nx, ny = int(round(TP / h)), int(round((HMBI + HM + E + HST) / h))
    xc = (np.arange(nx) + 0.5) * h
    yc = (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(xc, yc)
    mat = np.zeros((ny, nx), int)
    mat[Y < HMBI] = 1
    pm = (Y > HMBI) & (Y < HMBI + HM) & (X > (TP - TM) / 2) & (X < (TP + TM) / 2)
    mat[pm] = 2
    y_st = HMBI + HM + E
    mat[Y > y_st] = 1
    Jz = np.zeros((ny, nx))
    for (x0, x1), j in zip(SLOTS, J):
        s = (X > x0) & (X < x1) & (Y > y_st) & (Y < y_st + HS)
        mat[s] = 0
        Jz[s] = j
    return Problem(np.full(nx, h), np.full(ny, h), mat, np.zeros((ny, nx)), np.where(pm, Br, 0.0), Jz, la=1.0,
                   iron=iron, mur_iron=7500.0, anti=True)


def cell_B(model, a):
    P = model.P
    bx, by = model.cell_B(a) if isinstance(model, FE) else model.B(a)
    return bx.reshape(P.ny, P.nx), by.reshape(P.ny, P.nx)


def sample(P, BX, BY, x, y):
    """bilinear interpolation of cell-centre values; anti-periodic ghost columns"""
    xc = (np.arange(P.nx) + 0.5) * P.dx[0]
    yc = (np.arange(P.ny) + 0.5) * P.dy[0]
    s = -1.0 if P.anti else 1.0
    xg = np.r_[xc[0] - P.dx[0], xc, xc[-1] + P.dx[0]]
    out = []
    for Z in (BX, BY):
        Zg = np.c_[s * Z[:, -1], Z, s * Z[:, 0]]
        f = RegularGridInterpolator((yc, xg), Zg)
        out.append(f(np.c_[np.full_like(x, y), x]))
    return out


def coil_flux(model, a, la=1.0):
    """flux linkage per turn of a coil in slots 1 (go) and 3 (return): la (mean A slot 1 - mean A slot 3)"""
    P = model.P
    A = model.V.full(a)
    xv, yv = P.x_edges(), P.y_edges()
    Xv, Yv = np.meshgrid(xv, yv)
    y_st = HMBI + HM + E
    m = lambda x0, x1: A[(Xv >= x0) & (Xv <= x1) & (Yv >= y_st) & (Yv <= y_st + HS)].mean()
    return la * (m(*SLOTS[0]) - m(*SLOTS[2]))


def gap_metrics(P, BX, BY, y=20.75e-3, n=480):
    x = (np.arange(n) + 0.5) * TP / n
    bx, by = sample(P, BX, BY, x, y)
    B1 = 2 / TP * np.sum(by * np.sin(np.pi * x / TP)) * TP / n
    Fx = np.sum(bx * by) / MU0 * TP / n * P.la                   # thrust per pole [N]
    return x, bx, by, B1, Fx


def run(model_cls, P, **kw):
    m = model_cls(P)
    s = m.solve(**kw)
    BX, BY = cell_B(m, s["a"])
    return m, s, BX, BY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default=join(HERE, "flpm_test.png"))
    ap.add_argument("--out", default=join(HERE, "flpm_test.json"))
    ap.add_argument("--fe-ref", type=float, default=0.125e-3)
    a = ap.parse_args()
    res = {}
    # ------------------------------------------------------------------ 1. linear, against FLUX2D
    ref = {k: np.loadtxt(join(HERE, "ref", f), delimiter=",") for k, f in
           (("oc75", "flpm_flux2d_oc_y20p75mm.csv"), ("oc25", "flpm_flux2d_oc_y20p25mm.csv"),
            ("arf75", "flpm_flux2d_arf_y20p75mm.csv"))}
    J5 = 5e6
    cases = dict(oc=dict(Br=1.2, J=(0, 0, 0)), arf=dict(Br=0.0, J=(0.5 * J5, J5, 0.5 * J5)))
    lin = {}
    plots = {}
    for name, cfg in cases.items():
        for meth, cls, h in (("MBGRN 0.5", MBGRN, 0.5e-3), ("FE 0.5", FE, 0.5e-3), ("FE ref", FE, a.fe_ref)):
            P = flpm(h=h, **cfg)
            m, s, BX, BY = run(cls, P)
            for key, y in ((("oc75", 20.75e-3), ("oc25", 20.25e-3)) if name == "oc" else (("arf75", 20.75e-3),)):
                r = ref[key]
                bx, by = sample(P, BX, BY, np.clip(r[:, 0], 1e-9, TP - 1e-9), y)
                nrm = np.sqrt(np.mean(r[:, 2] ** 2))
                lin[f"{key} {meth}"] = dict(rms_By_pct=float(np.sqrt(np.mean((by - r[:, 2]) ** 2)) / nrm * 100),
                                            rms_Bx_pct=float(np.sqrt(np.mean((bx - r[:, 1]) ** 2)) / nrm * 100),
                                            n=s["n"], t_s=round(s["t"], 3))
                plots[f"{key} {meth}"] = (r[:, 0], bx, by)
    res["linear_vs_FLUX2D"] = lin
    # ------------------------------------------------------------------ 2. saturation, NO25
    from opt.materials import BHCurve
    G = json.load(open(join(ROOT, "jmag", "kth_design", "ODYSSEV_Gmix_N33_11t8p_L116_NO25_geometry.json")))
    bh = G["steel_BH"]
    no25 = BHCurve(np.array(bh["H_A_per_m"]), np.array(bh["B_T"]), Kf=0.95, name="NO25")
    J10 = 10e6
    sat = {}
    for name, cfg in (("oc", dict(Br=1.2, J=(0, 0, 0))), ("q_load_10Amm2", dict(Br=1.2, J=(0.5 * J10, J10, 0.5 * J10)))):
        P = flpm(h=a.fe_ref, iron=no25, **cfg)
        m, s, BX, BY = run(FE, P)
        x, bxr, byr, B1r, Fxr = gap_metrics(P, BX, BY)
        psir = coil_flux(m, s["a"])
        Bst = np.sqrt(BX ** 2 + BY ** 2)[P.mat == 1].max()
        rows = {"FE ref": dict(h_mm=a.fe_ref * 1e3, n=s["n"], it=s["it"], t_s=round(s["t"], 2), B1=B1r, Fx_N=Fxr,
                               psi_mWb=psir * 1e3, Bmax_iron=float(Bst))}
        plots[f"sat {name} FE ref"] = (x, bxr, byr)
        nrm = np.sqrt(np.mean(byr ** 2))
        for meth, cls in (("MBGRN", MBGRN), ("FE", FE)):
            for h in (1.0e-3, 0.5e-3, 0.25e-3):
                P = flpm(h=h, iron=no25, **cfg)
                m, s, BX, BY = run(cls, P)
                x, bx, by, B1, Fx = gap_metrics(P, BX, BY)
                psi = coil_flux(m, s["a"])
                rows[f"{meth} {h * 1e3:g}"] = dict(h_mm=h * 1e3, n=s["n"], it=s["it"], t_s=round(s["t"], 3),
                                                   B1_err_pct=(B1 / B1r - 1) * 100,
                                                   By_rms_err_pct=float(np.sqrt(np.mean((by - byr) ** 2)) / nrm * 100),
                                                   Fx_N=Fx, psi_err_pct=(psi / psir - 1) * 100)
                plots[f"sat {name} {meth} {h * 1e3:g}"] = (x, bx, by)
        sat[name] = rows
    res["saturation_NO25"] = sat
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
    figure(plots, ref, a.fig)


def figure(plots, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for k, (key, title) in enumerate((("oc75", "open circuit, linear, y = 20.75 mm"), ("arf75", "armature reaction, linear, y = 20.75 mm"))):
        A = ax[0, k]
        r = ref[key]
        A.plot(r[:, 0] * 1e3, r[:, 2], "o", ms=2.5, mfc="none", color="0.4", label="By FLUX2D")
        A.plot(r[:, 0] * 1e3, r[:, 1], "d", ms=2.5, mfc="none", color="0.7", label="Bx FLUX2D")
        x, bx, by = plots[f"{key} MBGRN 0.5"]
        A.plot(x * 1e3, by, "-", lw=1.2, label="By MBGRN 0.5 mm")
        A.plot(x * 1e3, bx, "--", lw=1.2, label="Bx MBGRN 0.5 mm")
        A.set_title(title, fontsize=9)
        A.set_xlabel("x [mm]")
        A.set_ylabel("B [T]")
        A.legend(fontsize=7)
    for k, name in enumerate(("oc", "q_load_10Amm2")):
        A = ax[1, k]
        x, bx, by = plots[f"sat {name} FE ref"]
        A.plot(x * 1e3, by, "k-", lw=2, alpha=0.4, label="By FE 0.125 mm")
        for h, st in (("1", ":"), ("0.5", "--"), ("0.25", "-")):
            x, bx, by = plots[f"sat {name} MBGRN {h}"]
            A.plot(x * 1e3, by, st, lw=1, label=f"By MBGRN {h} mm")
        A.set_title(f"NO25 saturation, {name}, y = 20.75 mm", fontsize=9)
        A.set_xlabel("x [mm]")
        A.set_ylabel("By [T]")
        A.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    main()
