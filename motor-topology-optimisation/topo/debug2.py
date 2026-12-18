import json, glob, sys
import numpy as np
sys.path.insert(0, ".")
D = np.load("results/topo_v1/dataset.npz")
fam = D["family"]; T = D["mec_T"]; hf = D["has_fe"]
Tm = T.reshape(len(T), -1).max(1)
print("N", len(T), "has_fe", hf.sum())
for f in np.unique(fam):
    s = fam == f
    print(f"{f:9s} n {s.sum():5d}  MEC T_max@grid median {np.median(Tm[s]):6.1f}  p90 {np.percentile(Tm[s],90):6.1f}  max {Tm[s].max():6.1f}  frac>230 {np.mean(Tm[s]>230):.3f}")
fe = D["fe_T"].reshape(len(T), -1).max(1)
print("FE vs MEC T_max (has_fe):", np.c_[Tm[hf][:8], fe[hf][:8]].round(1).tolist())
g = D["gates"]; print("gate names", D["gate_names"]); print("FE gates sample", np.round(g[hf][:6], 3).tolist())
# opt_run2 reference
try:
    O = np.load("results/mec_v1/dataset.npz")
    To = O["mec_T"].reshape(len(O["mec_T"]), -1).max(1)
    print("opt_run2 MEC T_max median", np.median(To), "p10", np.percentile(To, 10))
except Exception as e:
    print(e)
from mec.vae import load_model, predict
torch, model, ck = load_model("results/vae_topo/model.pt")
idx = np.random.default_rng(0).permutation(len(T))[:200]
p = predict(torch, model, ck, D["images"][idx], ((D["X"][idx] - [3.0, 0.0]) / [1.9, 10.0] * 2 - 1).astype(np.float32), psi_res=False)
Tp = p["T"].reshape(len(idx), -1).max(1)
print("VAE (MEC head) T_max vs MEC: mean rel err", np.mean(np.abs(Tp / Tm[idx] - 1)), "corr", np.corrcoef(Tp, Tm[idx])[0, 1])
print("pairs", np.c_[Tp[:8], Tm[idx][:8]].round(1).tolist())
R = json.load(open(sorted(glob.glob("results/topo_search2*/gen_*.json") + glob.glob("results/topo_search1/gen_*.json"))[-1]))["recs"]
print("search T_map_max", np.percentile([r.get("T_map_max", np.nan) for r in R], [0, 50, 100]))
