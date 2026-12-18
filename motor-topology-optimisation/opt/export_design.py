# -*- coding: utf-8 -*-
"""
Export an optimisation design (opt/nsga2 parameters + sizing) to the files the rest of the IPMSM workflow uses:
    data/machines/<name>.json                    pyleecan machine (FEMM pipeline: src/run_odyssev_gmix.py)
    jmag/kth_design/<name>_geometry.json/.png    JMAG geometry (jmag/export_kth_geometry.py)
    jmag/kth_design/<name>.dxf                   DXF of rotor + stator (for UCL)
    jmag/kth_design/<name>_dimensions.json       design variables, rotor dimensions, sizing results

The base is V0 (ODYSSEV_Gmix_N33_11t8p_L116_NO25: NO25 steel, magnet grade, winding layout, end winding 30 mm).
Changed: stator slot (parallel teeth w_t, slot bottom + d_s -> SlotW21 W1, W2, H2; opening, tips, bore, OD kept),
winding Ntcoil / Npcp, stack length L, conductor for bare-Cu fill 0.37, rotor holes (opt/rotor_param pockets,
magnetisation perpendicular to each magnet).

python -m opt.export_design --params design.json --name KTH_IPMSM_v2A
design.json: {"x": {...rotor + w_t, d_s...}, "Nt": 17, "a": 8, "L": 88.05}  (one row of results/<run>/pareto.csv
also works: columns x_*, Nt, a, L)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from math import pi, tan, cos, sin
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, join(ROOT, "src"))
sys.path.insert(0, join(ROOT, "src", "rotor_layout_v1"))

BASE = join(ROOT, "data", "machines", "ODYSSEV_Gmix_N33_11t8p_L116_NO25.json")
FILL = 0.37
H_EW = 0.030


def read_params(path):
    if path.endswith(".csv"):
        import pandas as pd
        d = pd.read_csv(path).iloc[0]
        x = {k[2:]: float(d[k]) for k in d.index if k.startswith("x_")}
        return dict(x=x, Nt=int(d["Nt"]), a=int(d["a"]), L=float(d["L"]))
    d = json.load(open(path))
    return d


def slot_dims(Rint, H0, H1, Zs, w_t, d_s):
    """SlotW21 W1, W2, H2 [m] for parallel teeth of width w_t [mm] and slot bottom moved out by d_s [mm]
    (same construction as opt/geom.stator_variant, exact in the slot-centre frame)"""
    from opt.geom import V0_X_BOT
    a = pi / Zs
    r_t = Rint + H0 + H1                                   # slot body top (slot frame X) [m]
    x_b = (V0_X_BOT + d_s) * 1e-3                          # slot bottom in the tooth frame [m]
    X_b = x_b * cos(a) + w_t / 2 * 1e-3 * sin(a)
    W = lambda X: 2 * (X * tan(a) - w_t / 2 * 1e-3 / cos(a))
    return W(r_t), W(X_b), X_b - r_t


def build_machine(P, name):
    import numpy_compat  # noqa: F401
    from pyleecan.Classes.SlotW21 import SlotW21
    import design_variants as dv
    import build_odyssev_gmix_slot as bs
    import winding_model as wmod
    x = P["x"]
    m, *_ = dv.make_variant_machine(BASE, int(P["Nt"]), int(P["a"]), L=P["L"] * 1e-3, fill=FILL)
    s, sl = m.stator, m.stator.slot
    W1, W2, H2 = slot_dims(s.Rint, sl.H0, sl.H1, sl.Zs, x["w_t"], x["d_s"])
    s.slot = SlotW21(Zs=sl.Zs, W0=sl.W0, H0=sl.H0, H1=sl.H1, H1_is_rad=False, W1=W1, W2=W2, H2=H2)
    bs.set_conductor(m, FILL)
    wmod.apply_end_winding(m, H_EW)
    m.name = name
    return m


def rotor_holes(M, x):
    """replace the rotor holes of the machine dict M by the opt/rotor_param pockets (same hole / magnet order as
    V0: outer_V [V+, voids, V-, voids], inner_U4 [S+, voids, A+, voids, S-, voids, A-, voids])"""
    from opt import rotor_param as rp
    import make_machine as mm                              # src/rotor_layout_v1 (segment / arc / surface writers)
    g = rp.build({k: v for k, v in x.items() if k not in ("w_t", "d_s")})
    outer, inner = mm.holes(g)
    ang = {k: float(np.arctan2(v[1], v[0])) for k, v in g["mdir"].items()}
    off = {"outer_V": {"magnet_0": ang["V"], "magnet_1": -ang["V"]},
           "inner_U4": {"magnet_0": ang["S"], "magnet_1": ang["A"], "magnet_2": -ang["S"], "magnet_3": -ang["A"]}}
    for h in M["rotor"]["hole"]:
        h["surf_list"] = outer if h["name"] == "outer_V" else inner
        h["magnetization_dict_offset"] = off[h["name"]]
    return g


def dimensions(g, P, m):
    from opt import rotor_param as rp
    vi, meas = rp.checks(g)
    sl = m.stator.slot
    geo = bs_geometry(m)
    out = dict(name=m.name, params=P, rotor=dict(magnet_area_per_pole_mm2=rp.magnet_area(g),
                                                    magnets={k: dict(width=float(np.linalg.norm(v[1] - v[0])),
                                                                     thickness=float(np.linalg.norm(v[2] - v[1])))
                                                             for k, v in g["mag"].items()},
                                                    measures={k: (float(v) if not isinstance(v, bool) else v)
                                                              for k, v in meas.items()},
                                                    derived={k: float(g["p"][k]) for k in ("xV", "phiA", "wA")}),
               stator=dict(W0_mm=sl.W0 * 1e3, W1_mm=sl.W1 * 1e3, W2_mm=sl.W2 * 1e3, H2_mm=sl.H2 * 1e3,
                           tooth_mm=geo["b_t"] * 1e3, yoke_mm=geo["h_y"] * 1e3, A_wind_mm2=geo["A_wind"] * 1e6),
               winding=dict(Ntcoil=m.stator.winding.Ntcoil, Npcp=m.stator.winding.Npcp, fill=FILL,
                            Nwppc=m.stator.winding.conductor.Nwppc, Wwire_mm=m.stator.winding.conductor.Wwire * 1e3),
               L_mm=m.stator.L1 * 1e3, magnet_mass_kg=float(m.rotor.comp_masses()["Mmag"]))
    return out


def bs_geometry(m):
    import build_odyssev_gmix_slot as bs
    return bs.geometry(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-machine", default=join(ROOT, "data", "machines"))
    ap.add_argument("--out-jmag", default=join(ROOT, "jmag", "kth_design"))
    a = ap.parse_args()
    P = read_params(a.params)
    m = build_machine(P, a.name)
    tmp = join(a.out_machine, a.name + ".json")
    if os.path.exists(tmp):
        raise SystemExit(f"{tmp} exists - not overwritten (delete it or use another --name)")
    m.save(tmp)
    M = json.load(open(tmp))
    g = rotor_holes(M, P["x"])
    json.dump(M, open(tmp, "w"), indent=1)
    from pyleecan.Functions.load import load
    m = load(tmp)                                          # re-load: check that pyleecan accepts the holes
    print(f"machine  {tmp}: magnets {m.rotor.comp_masses()['Mmag']:.3f} kg, "
          f"R_s(120 C) {__import__('winding_model').resistance(m, 120.0, H_EW)['R'] * 1e3:.1f} mOhm")
    os.makedirs(a.out_jmag, exist_ok=True)
    subprocess.run([sys.executable, join(ROOT, "jmag", "export_kth_geometry.py"), tmp, "--out", a.out_jmag],
                   check=True)
    gj = join(a.out_jmag, a.name + "_geometry.json")
    subprocess.run([sys.executable, join(ROOT, "src", "rotor_layout_v1", "to_dxf.py"), gj,
                    join(a.out_jmag, a.name + ".dxf")], check=True)
    d = dimensions(g, P, m)
    json.dump(d, open(join(a.out_jmag, a.name + "_dimensions.json"), "w"), indent=1, default=float)
    print(json.dumps({k: d[k] for k in ("stator", "winding", "L_mm", "magnet_mass_kg")}, indent=1, default=float))


if __name__ == "__main__":
    main()
