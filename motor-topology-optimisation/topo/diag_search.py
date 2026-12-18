"""Summary of a latent-search run: cv / violations / torque / stress per generation, best designs of the last one.
    python topo/diag_search.py results/topo_search_v2"""
import glob
import json
import sys
from collections import Counter

import numpy as np

folder = sys.argv[1]
G = sorted(glob.glob(folder + "/gen_*.json"))
for g in (G[0], G[len(G) // 2], G[-1]):
    R = json.load(open(g))["recs"]
    ok = [r for r in R if r.get("stage") == "ok"]
    cv = np.array([r["cv"] for r in ok])
    V = Counter(k for r in ok for k, v in ((r.get("info") or {}).get("viol") or {}).items() if v and v > 0)
    T = np.array([r.get("T_map_max", np.nan) for r in ok])
    s = np.array([r.get("sigma") or np.nan for r in ok], float)
    L = np.array([(r.get("info") or {}).get("L") or np.nan for r in ok], float)
    print(f"== {g.split('/')[-1]}: {len(R)} recs, stages {dict(Counter(r.get('stage') for r in R))}")
    print(f"   cv p0/p10/p50 {cv.min():.4g}/{np.percentile(cv, 10):.4g}/{np.median(cv):.4g}   T_map_max p50/p90/max "
          f"{np.nanmedian(T):.0f}/{np.nanpercentile(T, 90):.0f}/{np.nanmax(T):.0f}   sigma p50 {np.nanmedian(s):.0f}  L p50 {np.nanmedian(L):.0f}")
    print("   violated (count):", dict(V.most_common()))
R = json.load(open(G[-1]))["recs"]
best = sorted([r for r in R if r.get("stage") == "ok"], key=lambda r: r["cv"])[:8]
for r in best:
    i = r.get("info") or {}
    print(f"   cv {r['cv']:.4f} f {[round(x, 3) for x in r['f']]} T_map {r.get('T_map_max', 0):.0f} sigma {r.get('sigma') or 0:.0f} "
          f"L {i.get('L')} T_max {i.get('T_max')} viol { {k: round(v, 3) for k, v in (i.get('viol') or {}).items() if v and v > 0} }")
