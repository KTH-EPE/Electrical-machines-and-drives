# -*- coding: utf-8 -*-
"""v3d front (best FE L 98.3 mm, 1.53 kg) is worse than the parametric v2A/v2B (88.0 / 93.5 mm, 1.06 / 1.04 kg),
which sit inside the VU search space. Put v2A/v2B through the v3d pipeline (VAE + FE demag + sizing) and the FE
verification: if they come out feasible the search missed them (seeding / optimiser), otherwise the pipeline differs.
    python -m topo.check_v2seed
"""
import os
os.environ.setdefault("DEMAG", "1")
import json
import sys
from multiprocessing import Pool
from os.path import join, dirname, abspath
sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo import search as S          # noqa: E402
from topo import search_p as SP       # noqa: E402
from opt.rotor_param import DEFAULTS  # noqa: E402


def one(name):
    d = json.load(open(join("opt", "designs", f"KTH_IPMSM_{name}.json")))
    x = dict(d["x"])
    w_t, d_s = x.pop("w_t"), x.pop("d_s")
    q = {k: DEFAULTS[k] for k in ("r_c", "r_A", "r_E", "tiltE", "tiltA")}
    q.update(x)
    v = SP.to_x("VU", q, w_t, d_s)
    q2, _, _ = SP.to_q("VU", v)
    clip = {k: (round(q[k], 3), round(q2[k], 3)) for k in q if k in q2 and abs(q[k] - q2[k]) > 1e-6}
    rec = SP.evaluate_x(("VU", v))
    out = dict(name=name, opt=dict(L=d["L"], Nt=d["Nt"], a=d["a"]), clipped=clip,
               search={k: rec.get(k) for k in ("f", "cv", "stage", "why", "sigma", "T_map_max", "info")})
    if "pockets" in rec:
        vr = S._verify_one((rec, ""))
        ev = vr.get("ev") or {}
        out["fe"] = dict(f=ev.get("f"), cv=ev.get("cv"), sigma=vr.get("sec", {}).get("sigma_ucl_MPa"),
                         info={k: v for k, v in (ev.get("info") or {}).items() if k != "wltc"}, err=vr.get("err"))
    return out


if __name__ == "__main__":
    with Pool(2, initializer=S._init, initargs=("results/vae_topo_v2/model.pt", ([0.0], [1.0]))) as P:
        R = P.map(one, ["v2A", "v2B"])
    os.makedirs("topo/out/check_v2seed", exist_ok=True)
    json.dump(R, open("topo/out/check_v2seed/result.json", "w"), default=float, indent=1)
    for r in R:
        print(json.dumps(r, default=float)[:1500])
