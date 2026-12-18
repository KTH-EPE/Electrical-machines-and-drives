# -*- coding: utf-8 -*-
"""Dry run of the search chain on a few designs (before the overnight jobs): collect the labels so far, train a tiny
VAE (2 epochs), evaluate random and encoded latent points. python -m topo.dryrun results/topo_v1"""
import sys
import time
import numpy as np

sys.path.insert(0, ".")


def main(outdir):
    from topo.labels import collect
    from mec.vae import train, load_data
    from topo import search
    collect(outdir, outdir + "/dataset_try")
    D = load_data(outdir + "/dataset_try.npz")
    print("dataset", len(D["img"]), "has_fe", int(D["has_fe"].sum()), "core", "mec_core" in D)
    train(D, "results/vae_try", epochs=2, batch=64)
    lo, hi, mu, _ = search.latent_box("results/vae_try/model.pt", outdir + "/dataset_try.npz")
    search._init("results/vae_try/model.pt", (lo.tolist(), hi.tolist()))
    rng = np.random.default_rng(0)
    V = [np.r_[np.clip((mu[i] - lo) / (hi - lo), 0, 1), rng.random(2)] for i in rng.permutation(len(mu))[:4]]
    V += [rng.random(len(lo) + 2) for _ in range(2)]
    for v in V:
        t = time.time()
        r = search.evaluate_v(v)
        print(r["stage"], "cv", round(r["cv"], 3), "f", np.round(r["f"], 3), "sigma", r.get("sigma"), "legal", r.get("legal"),
              f"{time.time() - t:.1f} s", (r.get("info") or {}).get("viol"), r.get("err", ""))


if __name__ == "__main__":
    main(sys.argv[1])
