"""WLTC Cl.3 motor loss of V0 (116 mm, 11 turns / 8 paths, fill 0.34, I_lim 247 A pk) in the in-house chain,
same accounting as topo/wltc_control.py (D5.5 Table 9)."""
import json
import sys
from os.path import join, dirname, abspath

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import core  # noqa: E402
from opt.geom import pockets_from_json  # noqa: E402

C = core.C
G = json.load(open(join(ROOT, "jmag", "kth_design", "ODYSSEV_Gmix_N33_11t8p_L116_NO25_geometry.json")))
pk = pockets_from_json(G)
# V0 fails the generic UCL geometry rules and the stress limit (it is the reference, not a candidate):
# bypass the checks of core.section_pk and compute the rotor inertia and the EM maps directly
from opt.stress import rotor_stress  # noqa: E402
import numpy as np  # noqa: E402
Gs, _ = core.stator_props(C["w_t0"], 0.0)
sec = dict(magnet_area_mm2=core.magnet_area(pk))
s_ = rotor_stress(pk, core.R_R, core.R_I, 4, C["n_mech"], h_pocket=0.1, return_mesh=True)
sec["sigma_ucl_MPa"] = s_["vm_max"] * C["sigma_ucl"] / C["sigma_fe_uclmin"] / 1e6
Pt = s_["V"][s_["T"]]
area = 0.5 * np.abs((Pt[:, 1, 0] - Pt[:, 0, 0]) * (Pt[:, 2, 1] - Pt[:, 0, 1]) - (Pt[:, 2, 0] - Pt[:, 0, 0]) * (Pt[:, 1, 1] - Pt[:, 0, 1]))
r2 = (Pt[:, :, 0] ** 2 + Pt[:, :, 1] ** 2).mean(1)
J_m = sum(8 * C["rho_m"] * abs(core.poly_area(p * 1e-3)) * np.mean(np.abs(p * 1e-3) ** 2) for k, p, _ in pk if k == "magnet")
sec["J_rotor_per_m"] = float(8 * C["rho_fe"] * C["Kf"] * np.sum(area * r2) + J_m)
sec["m_rotor_fe_per_m"] = float(8 * C["rho_fe"] * C["Kf"] * area.sum())
sec.update(core.em_maps(pk, Gs))
sec["stator"] = None                           # V0 stator and copper at fill 0.34 (C reference values)
sz = core.Sizing(sec)
L = C["L0"]
info = dict(L=L, m_mag=8 * sec["magnet_area_mm2"] * 1e-6 * L * 1e-3 * C["rho_m"], kN=1.0,
            R=C["R_act0"] + C["R_ew0"], I_lim=247.0)
w = core.wltc(sz, info)
kL = 1.0
r = sz.opt_point(10753.0, 1.0, kL, info["R"], info["I_lim"], T=27.4, k_fe=C["k_fe"])
P = 27.4 * 10753 * np.pi / 30
out = dict(info, sigma=sec.get("sigma_ucl_MPa"), wltc=w, eta_kpi=None if r is None else P / (P + r["P_cu"] + r["P_fe"]))
json.dump(out, open(join(HERE, "out", "wltc_t9", "ipmsm_v0.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
