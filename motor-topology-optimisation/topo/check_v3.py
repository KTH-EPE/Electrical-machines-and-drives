"""search v3 FE check failed (cv ~1.1, 'torque' at L 60): confirm it is demagnetisation, and check topo.search.demag_fe
against the full FE section (2026-12-11).  python -W ignore -m topo.check_v3"""
import json, time, numpy as np
from topo import search as S
from topo.core import from_json
from opt.evaluate import Sizing
for o in json.load(open("topo/out/search_v3/verify.json"))[:3]:
    sec, s = o["sec"], o["search"]
    sz = Sizing(sec)
    print("design", s["var"], "VAE L", round(s["f"][0], 1))
    for L in (80.0, 100.0, 122.0):
        r = sz.at_length(L)
        print("   FE sizing L", L, {k: round(v, 3) for k, v in r["viol"].items() if v > 0}, "Nt", r.get("Nt"), "a", r.get("a"))
    t = time.time()
    d = S.demag_fe(from_json(s["pockets"]), s["w_t"], s["d_s"], sec)
    print("   demag_fe %.1f s" % (time.time() - t), "mtpa", np.round(d["mtpa"], 3).tolist())
    print("   full section     mtpa", np.round(sec["demag"]["mtpa"], 3).tolist(), flush=True)
