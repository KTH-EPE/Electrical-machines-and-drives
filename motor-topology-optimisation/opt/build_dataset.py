# -*- coding: utf-8 -*-
"""
Collect cross-section evaluations (<run>/evals/*.json from opt.nsga2 or opt.sample_lhs) into one dataset for the
surrogate: <out>.npz (arrays) and <out>.json (names, units, counts).

Inputs  X [N, 19]          design variables (nsga2.NAMES), mm / deg
Targets (cross-section, reference winding Nt 11 / a 8, L0 116 mm; see evaluate.section)
  sigma_ucl_MPa [N]        calibrated rotor stress at 24 360 rpm              (all geometry-feasible samples)
  J_rotor_per_m, m_rotor_fe_per_m, magnet_area_mm2 [N]
  psi_d, psi_q, T [N, nq, nd]   dq maps on the (Id, Iq) grid, 70 C           (has_em)
  core_abc [N, 3, 3, 3]    Bertotti coefficients on the coarse grid           (has_em)
  dem_negId, dem_mtpa [N, 4, 2]  (margin Hk/|Hmin|, demagnetised fraction) at demag_I, 150 C
  dem_psi_d_negId [N, 4], dem_psi_m150 [N]
End labels (only where sizing ran): f [N, 2] (L mm, magnets kg), cv [N], L, T_max, n_b, t_acc, J_rated, eta_kpi, I_lim
source [N]: 0 nsga2, 1 lhs

python -m opt.build_dataset results/opt_run2 results/lhs_run1 --out results/dataset_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
sys.path.insert(0, dirname(HERE))

from opt.nsga2 import NAMES          # noqa: E402

SCAL = ("sigma_ucl_MPa", "J_rotor_per_m", "m_rotor_fe_per_m", "magnet_area_mm2")
END = ("L", "T_max", "n_b", "t_acc", "J_rated", "eta_kpi", "I_lim")


def load(folders):
    rows = []
    for fo in folders:
        for p in sorted(glob.glob(join(fo, "evals", "*.json"))):
            try:
                rows.append(json.load(open(p)))
            except Exception:
                print("unreadable:", p)
    return rows


def build(rows):
    N = len(rows)
    nan = lambda *s: np.full((N,) + s, np.nan)
    X = np.array([[r["x"][k] for k in NAMES] for r in rows], float)
    em0 = next((r["sec"] for r in rows if "psi_d" in r.get("sec", {})), None)
    if em0 is None:
        raise SystemExit("no evaluation with EM maps")
    Id, Iq = np.array(em0["Id"]), np.array(em0["Iq"])
    cId, cIq = np.array(em0["core_Id"]), np.array(em0["core_Iq"])
    dI = np.array(em0["demag"]["I"])
    D = dict(X=X, source=np.array([1 if r.get("source") == "lhs" else 0 for r in rows], np.int8),
             ok_geom=np.zeros(N, bool), has_em=np.zeros(N, bool), error=np.zeros(N, bool), t_eval=nan(),
             Id=Id, Iq=Iq, core_Id=cId, core_Iq=cIq, demag_I=dI,
             psi_d=nan(len(Iq), len(Id)), psi_q=nan(len(Iq), len(Id)), T=nan(len(Iq), len(Id)),
             core_abc=nan(len(cIq), len(cId), 3), dem_negId=nan(len(dI), 2), dem_mtpa=nan(len(dI), 2),
             dem_psi_d_negId=nan(len(dI)), dem_psi_m150=nan(), f=nan(2), cv=nan(),
             **{k: nan() for k in SCAL + END})
    for i, r in enumerate(rows):
        D["t_eval"][i] = r.get("t", np.nan)
        D["error"][i] = "error" in r
        s = r.get("sec", {})
        D["ok_geom"][i] = bool(s.get("ok_geom", False))
        for k in SCAL:
            if k in s:
                D[k][i] = s[k]
        if "psi_d" in s:
            if not (np.allclose(s["Id"], Id) and np.allclose(s["Iq"], Iq)):
                raise SystemExit(f"sample {i}: different (Id, Iq) grid")
            D["has_em"][i] = True
            for k in ("psi_d", "psi_q", "T", "core_abc"):
                D[k][i] = np.array(s[k])
            dm = s["demag"]
            D["dem_negId"][i], D["dem_mtpa"][i] = np.array(dm["negId"]), np.array(dm["mtpa"])
            D["dem_psi_d_negId"][i], D["dem_psi_m150"][i] = np.array(dm["psi_d_negId"]), dm["psi_m150"]
        if "f" in r and r.get("cv", 1e9) < 1e3:
            D["f"][i], D["cv"][i] = r["f"], r["cv"]
            info = r.get("info") or {}
            for k in END:
                if isinstance(info.get(k), (int, float)):
                    D[k][i] = info[k]
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load(a.runs)
    D = build(rows)
    np.savez_compressed(a.out + ".npz", **D)
    meta = dict(runs=a.runs, names=NAMES, n=len(rows), n_lhs=int(D["source"].sum()),
                n_geom_ok=int(D["ok_geom"].sum()), n_em=int(D["has_em"].sum()), n_error=int(D["error"].sum()),
                n_sized=int(np.isfinite(D["cv"]).sum()), n_feasible=int((D["cv"] == 0).sum()),
                t_eval_median_s=float(np.nanmedian(D["t_eval"])),
                units=dict(X="mm / deg (phi*, psiB)", psi="Wb (Nt 11, a 8, L 116 mm)", T="Nm", sigma="MPa",
                           J_rotor_per_m="kg m2 / m", core_abc="W per Hz^k at L 116 mm (raw, k_fe 1)"))
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
