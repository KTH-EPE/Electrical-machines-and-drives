"""v3 search found 0 feasible (torque short in every design, map torque ~half of the v2/VU searches).
Cross-check VAE v2 vs VAE v3 on the same rotors:
  1. dataset rotors per family: label max T (MEC, FE) vs predicted max T of each model (same img/cond)
  2. search path (legalised pockets -> stress_em_size): v3d VU gen-30 (feasible with v2) and v3f gen-30 under both models
"""
import json
import sys
import time
from os.path import dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))

MODELS = dict(v2="results/vae_topo_v2/model.pt", v3="results/vae_topo_v3/model.pt")
DATA = "results/topo_v3/dataset.npz"


def part1(rng):
    from mec.vae import load_model, load_data, predict
    D = load_data(DATA)
    fam = np.asarray(D.get("family", np.array(["?"] * len(D["img"]))))
    idx = []
    for f in np.unique(fam):
        w = np.where(fam == f)[0]
        idx += list(rng.permutation(w)[:24])
    idx = np.array(idx)
    lab_mec = D["mec_T"][idx].max(1)
    lab_fe = np.where(D["has_fe"][idx], D["fe_T"][idx].max(1), np.nan)
    pred = {}
    for name, path in MODELS.items():
        torch, model, ck = load_model(path)
        for res in (False, True):
            p = predict(torch, model, ck, D["img"][idx], D["cond"][idx], psi_res=res)
            pred[f"{name}{'_res' if res else '_mec'}"] = p["T"].reshape(len(idx), -1).max(1)
    print("part 1: max T over the 8x8 map [Nm], median per family (n=24 each)")
    print(f"{'family':8s} {'MEC lab':>8s} {'FE lab':>8s} " + " ".join(f"{k:>8s}" for k in pred))
    for f in np.unique(fam[idx]):
        m = fam[idx] == f
        print(f"{str(f):8s} {np.median(lab_mec[m]):8.1f} {np.nanmedian(lab_fe[m]) if np.isfinite(lab_fe[m]).any() else float('nan'):8.1f} "
              + " ".join(f"{np.median(v[m]):8.1f}" for v in pred.values()))
    print("label keys:", sorted(k for k in np.load(DATA).files)[:40])


def part2():
    import topo.search as S
    from topo.core import from_json
    sets = {}
    g = json.load(open("topo/out/gens/topo_search_v3d/VU_gen_030.json"))["recs"]
    sets["v3d_VU_g30"] = [r for r in g if r["cv"] == 0][:10]
    g = json.load(open("topo/out/gens/topo_search_v3f/gen_030.json"))["recs"]
    sets["v3f_g30"] = sorted([r for r in g if "pockets" in r], key=lambda r: r["cv"])[:10]
    print("\npart 2: search path, T_map_max / cv / L per design")
    for name, path in MODELS.items():
        S._init(path, ([0.0], [1.0]))
        for res in (False, True):
            S.PSI_RES = res
            for sn, recs in sets.items():
                out = []
                for r in recs:
                    pk = from_json(r["pockets"])
                    v = r["v"]
                    cond = np.array([2 * v[-2] - 1, 2 * v[-1] - 1], np.float32)
                    try:
                        q = S.stress_em_size(pk, r["w_t"], r["d_s"], cond, {}, time.time())
                        out.append((q.get("T_map_max", np.nan), q["cv"], (q.get("info") or {}).get("L"), q["stage"]))
                    except Exception as e:
                        out.append((np.nan, np.nan, None, repr(e)[:60]))
                T = np.array([o[0] for o in out], float)
                cv = np.array([o[1] for o in out], float)
                print(f"  model {name} psi_res={res} {sn:12s}: orig T_map {np.median([r.get('T_map_max', np.nan) for r in recs]):6.1f}"
                      f" | now T_map med {np.nanmedian(T):6.1f}  feasible {(cv == 0).sum()}/{len(cv)}  cv med {np.nanmedian(cv):.3g}"
                      f"  stages {sorted(set(o[3] for o in out))}")


if __name__ == "__main__":
    part1(np.random.default_rng(0))
    part2()
