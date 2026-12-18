"""KTH_IPMSM V0: MBGRN map (on the FEMM grid) in the pmsm_maps format, point-by-point comparison with the FEMM map and the
max-torque curve of both map sets (tw_mapping, k_fe 1 = raw comparison).
python compare_femm.py <IPMSM/src> <FEMM run folder> <out folder> <backend scipy|ipopt> f1.csv f2.csv ..."""
import json
import os
import shutil
import sys
from os.path import join

import numpy as np
import pandas as pd

src, FE, OUT, backend = sys.argv[1:5]
sys.path.insert(0, src)
from pmsm_maps import read_map, write_map, map_file_name  # noqa: E402

R = pd.concat([pd.read_csv(c) for c in sys.argv[5:]]).sort_values(["Iq", "Id"])
os.makedirs(OUT, exist_ok=True)
MB = join(OUT, "MBGRN_maps")
os.makedirs(MB, exist_ok=True)
Id_g, Iq_g, _ = read_map(join(FE, map_file_name("Psi_d", "[Wb]")))
grid = lambda c: np.array([[R[np.isclose(R.Id, d) & np.isclose(R.Iq, q)][c].iloc[0] for d in Id_g] for q in Iq_g])
pd_, pq_, T_ = grid("psi_d"), grid("psi_q"), grid("T_dq")
pm = np.array([R[(R.Id == 0) & np.isclose(R.Iq, q)].psi_d.iloc[0] for q in Iq_g])
Ld = (pd_ - pm[:, None]) / Id_g[None, :] * 1e6
Lq = pq_ / Iq_g[:, None] * 1e6
for q, u, Z in (("Psi_d", "[Wb]", pd_), ("Psi_q", "[Wb]", pq_), ("Trq", "[Nm]", T_), ("L_d", "[uH]", Ld), ("L_q", "[uH]", Lq)):
    write_map(join(MB, map_file_name(q, u)), Id_g, Iq_g, Z)
pd.DataFrame({"Psi_m[Wb]": pm, "I_q[A]": Iq_g}).to_csv(join(MB, "Psi_m(I_q).csv"))
# FEMM's design parameters, loss maps and bearing model: MBGRN is magnetostatic (only so that the envelope code runs)
for f in ("Design_parameters.csv", map_file_name("P_fe", "[W]"), map_file_name("P_PM", "[W]"), "mech_loss.json"):
    if os.path.exists(join(FE, f)):
        shutil.copy(join(FE, f), join(MB, f))
R.to_csv(join(OUT, "MBGRN_points.csv"), index=False)

QU = [("Psi_d", "[Wb]", 1e3, "psi_d [mWb]"), ("Psi_q", "[Wb]", 1e3, "psi_q [mWb]"), ("Trq", "[Nm]", 1, "T [Nm]"),
      ("L_d", "[uH]", 1, "L_d [uH]"), ("L_q", "[uH]", 1, "L_q [uH]")]
rows, maps = [], {}
for q, u, s, lab in QU:
    F = read_map(join(FE, map_file_name(q, u)))[2]
    Mz = read_map(join(MB, map_file_name(q, u)))[2]
    maps[q] = (F, Mz)
    d = Mz - F
    sc = np.nanmax(np.abs(F))
    rel = np.abs(d) / np.maximum(np.abs(F), 0.05 * sc)
    rows.append({"quantity": lab, "FEMM range": f"{np.nanmin(F)*s:.4g} .. {np.nanmax(F)*s:.4g}", "mean diff": np.nanmean(d) * s,
                 "max |diff|": np.nanmax(np.abs(d)) * s, "median rel %": 100 * np.nanmedian(rel), "max rel %": 100 * np.nanmax(rel)})
tab = pd.DataFrame(rows)
tab.to_csv(join(OUT, "map_comparison.csv"), index=False)
a = pd.read_csv(join(FE, "Psi_m(I_q).csv"))
PM = pd.DataFrame(dict(Iq=Iq_g, FEMM=1e3 * a["Psi_m[Wb]"].to_numpy(), MBGRN=1e3 * pm))
PM["diff %"] = 100 * (PM.MBGRN / PM.FEMM - 1)
PM.to_csv(join(OUT, "psi_m_comparison.csv"), index=False)
F, Mz = maps["Trq"]
big = F > 50
tr = 100 * (Mz[big] / F[big] - 1)
In = np.hypot(*np.meshgrid(Id_g, Iq_g))
lines = [f"KTH_IPMSM V0: MBGRN (partial cells, sub 4, 288 x 195, {int(R.n.iloc[0])} unknowns) against FEMM (KTH_IPMSM_v0_inertia)",
         "rel. error w.r.t. max(|FEMM|, 5 % of max|FEMM|); raw comparison (k_fe 1)", "",
         tab.to_string(index=False, float_format=lambda x: f"{x:9.3f}"), "",
         f"torque, T_FEMM > 50 Nm: mean {tr.mean():+.2f} %, max |rel| {np.abs(tr).max():.2f} %",
         f"  |I| <= 300 A: mean {(100 * (Mz / F - 1))[big & (In <= 300)].mean():+.2f} %, max |rel| "
         f"{np.abs(100 * (Mz / F - 1))[big & (In <= 300)].max():.2f} %", "",
         "psi_m(Iq) [mWb]", PM.to_string(index=False, float_format=lambda x: f"{x:8.2f}"), "",
         f"MBGRN: {R.t.mean():.0f} s per point (6 rotor positions), {len(R)} points"]

# ---------------------------------------------------------------- envelope
import tw_mapping  # noqa: E402
spd = pd.read_csv(join(FE, "MaxTorque.csv"))
res = {}
for name, f in (("FEMM", FE), ("MBGRN", MB)):
    w = join(OUT, "_tw_" + name)
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    for fn in os.listdir(f):
        if fn.endswith((".csv", ".json")) and not fn.startswith(("OP_", "MaxTorque", "OperatingPoints")):
            shutil.copy(join(f, fn), join(w, fn))
    res[name] = tw_mapping.run(w, k_fe=1.0, I_max_rms=247.0 / np.sqrt(2) - 1e-6, V_dc=1200.0, make_plots=False, verbose=False,
                               backend=backend, speed_list=list(spd["n_r[rpm]"]))
    shutil.rmtree(w, ignore_errors=True)
T = pd.DataFrame({"n_r[rpm]": spd["n_r[rpm]"], "FEMM (stored run)": spd["Trq_max[Nm]"],
                  "FEMM": res["FEMM"]["DF_Tmax"]["Trq_max[Nm]"].to_numpy(), "MBGRN": res["MBGRN"]["DF_Tmax"]["Trq_max[Nm]"].to_numpy()})
T["MBGRN vs FEMM %"] = 100 * (T.MBGRN / T.FEMM - 1)
T.to_csv(join(OUT, f"max_torque_{backend}.csv"), index=False)
lines += ["", f"max-torque curve, 247 A pk, 1200 V dc, u_mod 0.95, bearing k_b of the FEMM run ({backend})",
          T.to_string(index=False, float_format=lambda x: f"{x:9.2f}"),
          f"base speed: FEMM {res['FEMM']['n_base']:.0f} rpm, MBGRN {res['MBGRN']['n_base']:.0f} rpm"]
open(join(OUT, "summary.txt"), "w").write("\n".join(lines))
print("\n".join(lines))

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(Iq_g)))
for k, (q, u, s, lab) in enumerate(QU):
    A = ax.flat[k]
    F, Mz = maps[q]
    for j, (iq, c) in enumerate(zip(Iq_g, cols)):
        A.plot(Id_g, F[j] * s, "-", color=c, lw=1.6, label=f"Iq {iq:.0f} A" if k == 0 else None)
        A.plot(Id_g, Mz[j] * s, "x", color=c, ms=6)
    A.set_xlabel("Id [A]"); A.set_ylabel(lab); A.grid(alpha=.3)
ax.flat[0].plot([], [], "k-", label="FEMM"); ax.flat[0].plot([], [], "kx", label="MBGRN"); ax.flat[0].legend(fontsize=7, ncol=2)
A = ax.flat[5]
A.plot(T["n_r[rpm]"], T.FEMM, "k-", label="FEMM"); A.plot(T["n_r[rpm]"], T.MBGRN, "x:", ms=6, label="MBGRN")
A2 = A.twinx(); A2.plot(T["n_r[rpm]"], T["MBGRN vs FEMM %"], "r--", lw=1); A2.set_ylabel("MBGRN vs FEMM [%]", color="r")
A.set_xlabel("speed [rpm]"); A.set_ylabel("max torque [Nm], 247 A pk, 1200 V"); A.grid(alpha=.3); A.legend(loc="lower left")
fig.suptitle("KTH_IPMSM V0: MBGRN (x) vs FEMM (lines)")
fig.tight_layout()
fig.savefig(join(OUT, "V0_mbgrn_vs_femm.png"), dpi=130)
