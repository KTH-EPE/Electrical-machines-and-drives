"""WLTC Cl.3 motor loss of v2A / v2B with loss-minimising control (MLPT) and with MTPA (minimum current, flux
weakening at the voltage limit), in-house FE chain (topo/core.py, IPOPT, k_fe 1.7, braking at |T|, bearings).
D5.5 Table 9 (IM vs IPMSM on the same cycle accounting).

python topo/wltc_control.py [--out topo/out/wltc_control.json]
"""
import argparse
import json
import sys
import types
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
ROOT = dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import core  # noqa: E402
from opt.evaluate import objectives, U_max  # noqa: E402


from core import solve_point as _solve  # noqa: E402


STATS = {"mlpt_retry": 0, "mlpt_fallback_mtpa": 0}


def opt_point_mode(self, n, kN, kL, R, I_lim, T=None, k_fe=None, mode="mlpt"):
    """as Sizing.opt_point. mode 'mtpa': minimum current at torque T (voltage and current limits), loss evaluated.
    mode 'mlpt': loss minimum; if IPOPT fails from the MTPA-table start, restart from the MTPA solution, and take
    the lower-loss of the two (a loss minimum can never be above the MTPA loss)."""
    if T is None:
        return self._opt_point_orig(n, kN, kL, R, I_lim, T=None)
    m = self.mtpa_at(T / kL)
    init = [m["id"], m["iq"]] if m else [-50.0, 50.0]
    rm = _solve(self, n, kN, kL, R, I_lim, T, k_fe, "mtpa", init)
    if mode == "mtpa":
        return rm
    r = _solve(self, n, kN, kL, R, I_lim, T, k_fe, "mlpt", init)
    if r is None and rm is not None:
        STATS["mlpt_retry"] += 1
        r = _solve(self, n, kN, kL, R, I_lim, T, k_fe, "mlpt", [rm["id_ref"], rm["iq_ref"]])
    if rm is not None and (r is None or r["P_cu"] + r["P_fe"] > rm["P_cu"] + rm["P_fe"]):
        STATS["mlpt_fallback_mtpa"] += 1
        r = rm
    return r


def kpi(sz, info, mode):
    kL = info["L"] / core.C["L0"]
    n, T = 10753.0, 27.4
    r = sz.opt_point(n, info["kN"], kL, info["R"], info["I_lim"], T=T, k_fe=core.C["k_fe"])
    if r is None:
        return None
    P = T * n * np.pi / 30
    return P / (P + r["P_cu"] + r["P_fe"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=join(HERE, "out", "wltc_control.json"))
    a = ap.parse_args()
    from opt import rotor_param as rp
    res = {}
    for name in ("KTH_IPMSM_v2A", "KTH_IPMSM_v2B"):
        D = json.load(open(join(ROOT, "opt", "designs", name + ".json")))
        x = D.get("x", D)
        q = {k: v for k, v in x.items() if k not in ("w_t", "d_s")}
        pk = rp.pockets(rp.build(q))
        sec = core.section_pk(pk, x.get("w_t", core.C["w_t0"]), x.get("d_s", 0.0))
        f, cv, info = objectives(sec)
        sz = core.Sizing(sec)
        sz._opt_point_orig = sz.opt_point
        out = dict(L=info["L"], m_mag=info["m_mag"], cv=cv)
        for mode in ("mlpt", "mtpa"):
            sz.opt_point = types.MethodType(lambda self, *ar, _m=mode, **kw: opt_point_mode(self, *ar, mode=_m, **kw), sz)
            w = core.wltc(sz, info)
            out[mode] = dict(Wh_km=w["Wh_km"], E_cu_Wh=w["E_cu_Wh"], E_fe_Wh=w["E_fe_Wh"], E_b_Wh=w["E_b_Wh"],
                             km=w["km"], outside=w["outside_envelope"], eta_kpi=kpi(sz, info, mode), stats=dict(STATS))
            STATS.update(mlpt_retry=0, mlpt_fallback_mtpa=0)
        res[name] = out
        print(name, json.dumps(out, default=float), flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
