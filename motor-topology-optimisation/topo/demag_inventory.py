"""Inventory of FE demagnetisation labels available for a VAE demag head (2026-12-14).
A: opt datasets (mec_v1 dataset*.npz: dem_negId / dem_mtpa per current, V0 topology family)
B: topology FE labels (results/topo_*/fe/*.json: sec.demag)
C: search runs (results/topo_search_*/**/gen_*.json: info.demag at the sized current limit, with pockets)"""
import glob
import json
import os
import tarfile

import numpy as np


def npz_part():
    for f in ["results/mec_v1/dataset.npz", "results/mec_v1/dataset_v2.npz", "results/topo_v3/dataset.npz",
              "results/topo_v3al1/dataset.npz"]:
        if not os.path.exists(f):
            print(f"A {f}: missing")
            continue
        D = np.load(f, allow_pickle=True)
        keys = [k for k in D.files if "dem" in k]
        msg = f"A {f}: N {len(D[D.files[0]])}, demag keys {keys}"
        if "dem_negId" in D.files:
            ok = np.isfinite(D["dem_negId"]).all(axis=(1, 2))
            msg += f", with demag {ok.sum()}"
        print(msg, flush=True)


def fe_part():
    for folder in sorted(glob.glob("results/topo_*")):
        if "search" in folder:
            continue
        files = glob.glob(os.path.join(folder, "fe", "*.json"))
        n, nd, frac_ok, margins = 0, 0, 0, []
        for p in files:
            try:
                r = json.load(open(p))
            except Exception:
                continue
            n += 1
            dm = (r.get("sec") or {}).get("demag")
            if dm:
                nd += 1
                m = min(min(a for a, _ in dm["negId"]), min(a for a, _ in dm["mtpa"]))
                margins.append(m)
        tars = glob.glob(os.path.join(folder, "*.tar*"))
        print(f"B {folder}: fe json {n}, with demag {nd}" + (f", min margin median {np.median(margins):.2f}" if margins else "")
              + (f"; tars {[os.path.basename(t) for t in tars]}" if tars else ""), flush=True)


def search_part():
    seen, rows = set(), {}
    for f in glob.glob("results/topo_search_*/**/*gen_*.json", recursive=True) + glob.glob("results/topo_search_*/*gen_*.json"):
        run = f.split("/")[1]
        try:
            R = json.load(open(f))["recs"]
        except Exception:
            continue
        for r in R:
            dm = (r.get("info") or {}).get("demag")
            if not dm or "pockets" not in r:
                continue
            k = json.dumps(r["pockets"], sort_keys=True)[:4000] + str(r.get("w_t")) + str(r.get("d_s"))
            if k in seen:
                continue
            seen.add(k)
            st = rows.setdefault(run, dict(n=0, pass_=0))
            st["n"] += 1
            st["pass_"] += int((dm.get("frac") or 0) <= 1e-3)
    tot = sum(v["n"] for v in rows.values())
    for run, v in sorted(rows.items()):
        print(f"C {run}: unique designs with FE demag {v['n']}, pass {v['pass_']}", flush=True)
    print(f"C total unique {tot}")


if __name__ == "__main__":
    npz_part()
    fe_part()
    search_part()
