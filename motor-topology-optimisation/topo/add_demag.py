# -*- coding: utf-8 -*-
"""Add FE demagnetisation labels to a VAE dataset (in place, or to --out).

Per design (from sec["demag"] of the FE section, opt.evaluate.em_maps / topo.search.demag_fe; 150 C, reference
ampere-turns at demag_I = 150, 300, 450, 600 A):
  dem_negId [N, 4, 2]   (margin Hk/|Hmin|, demagnetised area fraction) under -Id
  dem_mtpa  [N, 4, 2]   the same on the MTPA angle
  dem_psi_d_negId [N, 4], dem_psi_m150 [N]   (for the steady short-circuit current in the sizing)
  has_dem [N]
Sources, looked up by design key: <dir>/fe/<key>.json (topo.labels), <dir>/evals/<key>.json (opt NSGA-II / LHS),
and fe/<key>.json members of <dir>/*.tar* (topo_v1 is archived).

    python -m topo.add_demag results/topo_v3al1/dataset.npz --src results/topo_v1 results/topo_v2 results/topo_v3f results/topo_al1
    python -m topo.add_demag results/mec_v1/dataset_v2.npz --src results/opt_run2 results/lhs_run1
"""
import argparse
import glob
import json
import os
import tarfile

import numpy as np

NI = 4


def _dem(R):
    s = R.get("sec") or {}
    return s.get("demag")


def lookup(srcs):
    """key -> demag dict, from json files and tar archives"""
    out = {}
    for d in srcs:
        for sub in ("fe", "evals"):
            for p in glob.glob(os.path.join(d, sub, "*.json")):
                k = os.path.splitext(os.path.basename(p))[0]
                if k in out:
                    continue
                try:
                    dm = _dem(json.load(open(p)))
                except Exception:
                    continue
                if dm:
                    out[k] = dm
        for t in glob.glob(os.path.join(d, "*.tar*")):
            try:
                with tarfile.open(t) as tf:
                    for m in tf:
                        n = m.name
                        if not (m.isfile() and n.endswith(".json") and "/fe/" in "/" + n):
                            continue
                        k = os.path.splitext(os.path.basename(n))[0]
                        if k in out:
                            continue
                        try:
                            dm = _dem(json.load(tf.extractfile(m)))
                        except Exception:
                            continue
                        if dm:
                            out[k] = dm
            except Exception as e:
                print(f"{t}: {e}")
        print(f"{d}: {len(out)} demag labels so far", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Z = np.load(a.dataset, allow_pickle=True)
    D = {k: Z[k] for k in Z.files}
    keys = [str(k) for k in D["keys"]]
    N = len(keys)
    L = lookup(a.src)
    neg, mt = np.full((N, NI, 2), np.nan), np.full((N, NI, 2), np.nan)
    pdn, pm = np.full((N, NI), np.nan), np.full(N, np.nan)
    has = np.zeros(N, bool)
    for i, k in enumerate(keys):
        dm = L.get(k)
        if dm is None or len(dm.get("negId", [])) != NI:
            continue
        neg[i], mt[i] = np.array(dm["negId"], float), np.array(dm["mtpa"], float)
        pdn[i], pm[i] = np.array(dm["psi_d_negId"], float), float(dm["psi_m150"])
        has[i] = np.isfinite(neg[i]).all() and np.isfinite(mt[i]).all()
    D.update(dem_negId=neg, dem_mtpa=mt, dem_psi_d_negId=pdn, dem_psi_m150=pm, has_dem=has,
             demag_I=np.array([150.0, 300.0, 450.0, 600.0]))
    out = a.out or a.dataset
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, **D)
    os.replace(tmp, out)
    m = np.minimum(neg[has, :, 0].min(1), mt[has, :, 0].min(1)) if has.any() else np.array([])
    fam = D.get("family")
    print(f"{out}: {has.sum()} / {N} designs with demag; min margin median {np.median(m) if len(m) else float('nan'):.2f}, "
          f"share >= 1: {np.mean(m >= 1) if len(m) else float('nan'):.2f}")
    if fam is not None and has.any():
        f = np.array([str(x) for x in fam])
        for u in np.unique(f[has]):
            print(f"   {u:10s} {np.sum(has & (f == u))}")


if __name__ == "__main__":
    main()
