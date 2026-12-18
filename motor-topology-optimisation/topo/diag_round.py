"""Why the warm-started latent search (v3w) has 0 feasible: feasible designs of the parametric searches, evaluated by
the search's own path (stress_em_size, VAE v3) (a) on their original pockets and (b) after encode -> decode ->
legalise -> fillet (the latent round trip). Prints T_map_max, cv, torque violation, stress, magnet area per design."""
import glob
import json
import sys
import time
from os.path import dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))


def main(n=6, model="results/vae_topo_v3/model.pt"):
    import topo.search as S
    from topo.core import from_json, image, magnet_area
    from topo.legalise import legalise
    from topo.fillet import fillet_pockets
    recs = []
    for f in sorted(glob.glob("results/topo_search_fe_warm/VU_gen_040.json")):
        recs += [r for r in json.load(open(f))["recs"] if r.get("cv") == 0 and "pockets" in r]
    recs = sorted(recs, key=lambda r: r["f"][0])
    recs = [recs[int(i)] for i in np.linspace(0, len(recs) - 1, n)]
    S._init(model, ([0.0], [1.0]))
    torch, mdl = S.G["torch"], S.G["model"]
    print(f"{'':3} {'case':10} {'T_map':>7} {'cv':>8} {'v_torque':>9} {'sigma':>7} {'mag mm2':>8} {'L':>6} stage")
    for k, r in enumerate(recs):
        cond = np.array([2 * (r["w_t"] - 3.0) / 1.9 - 1, 2 * r["d_s"] / 10.0 - 1], np.float32)
        pk0 = from_json(r["pockets"])
        cases = [("original", pk0)]
        with torch.no_grad():
            mu = mdl.encode(torch.from_numpy(image(pk0, R_i=38e-3)[None].astype(np.float32)))[0]
            im = mdl.decode(mu).numpy()[0]
        from topo.legalise import RULES
        for tag, fil, br in (("rt f1.0", 1.0, None), ("rt f2.2", 2.2, None), ("rt f2.2 b1.3", 2.2, 1.3), ("rt f2.2 b1.6", 2.2, 1.6)):
            rules = dict(RULES) if br is None else {**RULES, "bridge": br}
            pk1, info = legalise(im, rules=rules)
            if pk1 is not None and info.get("ok"):
                pk1, _ = fillet_pockets(pk1, fil)
                cases.append((tag, pk1))
            else:
                print(f"{k:3d} {tag}  legalise failed {info.get('viol') if info else ''}")
        for name, pk in cases:
            q = S.stress_em_size(pk, r["w_t"], r["d_s"], cond, {}, time.time())
            inf = q.get("info") or {}
            vt = (inf.get("viol") or {}).get("torque")
            print(f"{k:3d} {name:10} {q.get('T_map_max', float('nan')):7.1f} {q['cv']:8.3g} "
                  f"{(vt if vt is not None else float('nan')):9.3g} {q.get('sigma') or float('nan'):7.1f} "
                  f"{magnet_area(pk):8.1f} {inf.get('L') or float('nan'):6.1f} {q['stage']}", flush=True)
        print(f"    FE-in-loop record: L {r['f'][0]:.1f} m {r['f'][1]:.3f} sigma {r.get('sigma')}")


if __name__ == "__main__":
    main()
