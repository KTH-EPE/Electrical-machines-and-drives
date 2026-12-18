# -*- coding: utf-8 -*-
"""
Iron loss (Bertotti + NO25 loss table) and magnet eddy-current loss at the operating points of an ops CSV
(jmag/make_ops_kpi.py: name, n_rpm, Id_pk_A, Iq_pk_A, FEMM_T_em_Nm, FEMM_P_fe_W), with the in-house FE in dq0.

    python -m pmdq.run --geom jmag/kth_design/KTH_IPMSM_v2B_geometry.json \
                       --ops jmag/kth_design/ops_KTH_IPMSM_v2B_KPI.csv --out results/pmdq/KTH_IPMSM_v2B

Writes <out>/pmdq_losses.csv and pmdq_losses.md.  Iron loss is raw (k_fe 1) and also x k_fe (--k_fe, default 1.7,
CLAUDE.md rule 2).  Magnet loss: sigma (--sigma, S/m), axial segments (--n_axial), pieces across the width
(--n_width), mode rl (resistance limited) and reaction (eddy-current reaction field).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from os.path import join, dirname, abspath

import numpy as np
import pandas as pd

from .machine import PMMachine
from .ironloss import iron_loss
from .magnetloss import MagnetLoss
from .losstable import LossTable

ROOT = dirname(dirname(abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geom", required=True)
    ap.add_argument("--ops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n6", type=int, default=24)
    ap.add_argument("--h_rotor", type=float, default=0.6, help="rotor mesh size [mm]")
    ap.add_argument("--sigma", type=float, default=1 / 1.5e-6, help="magnet conductivity [S/m] (JMAG V0: 7.5e5)")
    ap.add_argument("--n_axial", type=int, default=1)
    ap.add_argument("--n_width", type=int, default=1)
    ap.add_argument("--k_fe", type=float, default=1.7)
    ap.add_argument("--steel", default=join(ROOT, "data", "materials", "NO25.json"))
    ap.add_argument("--table", default=join(ROOT, "jmag", "kth_design", "NO25_loss_W_per_kg.csv"))
    ap.add_argument("--density", type=float, default=7600.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = json.load(open(a.steel))["materials"]["NO25"]
    kh, kc, ke = (float(st["core_loss_" + k]) for k in ("kh", "kc", "ke"))
    tab = LossTable(a.table, density=a.density)
    m = PMMachine(a.geom, h_rotor=a.h_rotor * 1e-3)
    ml = MagnetLoss(m, n_width=a.n_width)
    ops = pd.read_csv(a.ops)
    rows = []
    for r in ops.itertuples():
        t0 = time.time()
        idq = (float(r.Id_pk_A), float(r.Iq_pk_A))
        f_e = r.n_rpm * m.p / 60
        S = m.sixth(idq, n6=a.n6)
        T = float(np.mean([m.torque(s) for s in S]))
        psi = np.mean([m.flux_dq0(s) for s in S], axis=0)
        fe_ = iron_loss(m, S, f_e, kh, kc, ke, tab)
        rl = ml.loss(S, f_e, a.sigma, "rl", n_axial=a.n_axial)
        rx = ml.loss(S, f_e, a.sigma, "reaction", n_axial=a.n_axial)
        row = dict(name=r.name, n_rpm=r.n_rpm, Id=idq[0], Iq=idq[1], T=T, T_FEMM=getattr(r, "FEMM_T_em_Nm", np.nan),
                   psi_d=psi[0], psi_q=psi[1], psi_0=psi[2],
                   Pfe_bertotti=fe_["total"]["bertotti"], Pfe_table=fe_["total"]["table"],
                   Pfe_FEMM=getattr(r, "FEMM_P_fe_W", np.nan))
        for k, v in fe_.items():
            if k != "total":
                row["Pfe_bertotti_" + k.replace(" ", "_")] = v["bertotti"]
                row["Pfe_table_" + k.replace(" ", "_")] = v["table"]
        row.update(Pfe_bertotti_kfe=a.k_fe * row["Pfe_bertotti"], Pfe_table_kfe=a.k_fe * row["Pfe_table"],
                   Pmag_rl_2d=rl["P2d"], Pmag_rl=rl["P"], Pmag_reaction=rx["P"],
                   Pmag_h18=float(rx["per_harmonic"][rx["h"] == 18].sum()),
                   Pmag_h36=float(rx["per_harmonic"][rx["h"] == 36].sum()), t_s=time.time() - t0)
        rows.append(row)
        print(f"{r.name:18s} T {T:7.2f} (FEMM {row['T_FEMM']:.2f})  P_fe Bertotti {row['Pfe_bertotti']:6.0f} W, "
              f"table {row['Pfe_table']:6.0f} W (FEMM {row['Pfe_FEMM']:.0f})  magnets rl {rl['P']:6.1f} W, "
              f"reaction {rx['P']:6.1f} W  [{row['t_s']:.0f} s]", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(join(a.out, "pmdq_losses.csv"), index=False)
    cols = ["name", "n_rpm", "Id", "Iq", "T", "T_FEMM", "Pfe_FEMM", "Pfe_bertotti", "Pfe_table", "Pmag_rl", "Pmag_reaction"]
    with open(join(a.out, "pmdq_losses.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# pmdq losses: {m.name}\n\n{a.geom}, ops {a.ops}; n6 {a.n6}, rotor mesh {a.h_rotor} mm; "
                 f"sigma_PM {a.sigma:.3g} S/m, {a.n_axial} axial x {a.n_width} width segments. "
                 f"Iron loss raw (k_fe 1); x{a.k_fe} for maps.\n\n")
        fh.write(D[cols].to_markdown(index=False, floatfmt=".1f"))
        fh.write("\n")
    print("->", join(a.out, "pmdq_losses.csv"))


if __name__ == "__main__":
    main()
