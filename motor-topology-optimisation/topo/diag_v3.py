"""Per-family MEC-vs-FE torque error on the merged topo_v3 dataset (only designs with FE labels)."""
import sys, numpy as np
D = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/topo_v3/dataset.npz")
fam, hf = D["family"], D["has_fe"]
eT, fT = D["mec_T"].reshape(len(fam), -1), D["fe_T"].reshape(len(fam), -1)
print("family  N  n_fe  mae_Nm  rel%(|T|>50)  med_rel%  p90_rel%  MEC/FE mean ratio")
for f in sorted(set(fam)):
    s = (fam == f) & hf
    a, b = eT[s], fT[s]
    big = np.abs(b) > 50
    r = np.abs(a[big] / b[big] - 1) * 100
    print(f"{f:4s} {int((fam == f).sum()):5d} {int(s.sum()):4d} {np.mean(np.abs(a - b)):7.2f} {r.mean():8.2f} {np.median(r):8.2f} "
          f"{np.percentile(r, 90):8.2f} {np.mean(a[big] / b[big]):7.3f}")
s = (fam == "F") & hf
if s.any():
    rr = np.nanmean(np.abs(eT[s] / np.where(np.abs(fT[s]) > 50, fT[s], np.nan) - 1), axis=1) * 100
    print("F per-design mean rel% quantiles 10/50/90/max:", np.nanpercentile(rr, [10, 50, 90, 100]).round(1))
    print("worst F keys:", list(D["keys"][s][np.argsort(-np.nan_to_num(rr))[:8]]))
    ks = D["keys"][s]; o = np.argsort(-np.nan_to_num(rr, nan=-1))
    import json; json.dump(dict(worst=[[str(ks[i]), float(rr[i])] for i in o[:12]], best=[[str(ks[i]), float(rr[i])] for i in o[::-1][:6] if np.isfinite(rr[i])],
        frac_gt20=float(np.nanmean(rr > 20)), frac_gt10=float(np.nanmean(rr > 10))), open("topo/out/v3/F_mec_vs_fe.json", "w"), indent=1)
