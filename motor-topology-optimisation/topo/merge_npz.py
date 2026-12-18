# -*- coding: utf-8 -*-
"""Concatenate topo.labels collect datasets (same layout): per-design arrays along axis 0, grid arrays from the first.
    python -m topo.merge_npz results/topo_v3/dataset.npz results/topo_v2/dataset.npz results/topo_v3f/dataset.npz"""
import os
import sys

import numpy as np

SHARED = ("gate_names", "Id", "Iq")


def merge(out, paths):
    Z = [np.load(p, allow_pickle=True) for p in paths]
    keys = sorted(set().union(*[z.files for z in Z]), key=lambda k: min(i for i, z in enumerate(Z) if k in z.files))
    D = {}

    def part(z, k, ref):
        if k in z.files:
            return z[k]
        n = len(z["keys"])
        if ref.dtype == bool:
            return np.zeros((n,) + ref.shape[1:], bool)
        return np.full((n,) + ref.shape[1:], np.nan)        # e.g. demag labels missing in an older dataset

    for k in keys:
        ref = next(z[k] for z in Z if k in z.files)
        D[k] = ref if k in SHARED or k == "demag_I" else np.concatenate([part(z, k, ref) for z in Z], 0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, **D)
    print(f"{out}: " + ", ".join(f"{os.path.basename(os.path.dirname(p))} {len(z['keys'])}" for p, z in zip(paths, Z))
          + f" -> {len(D['keys'])} designs, {int(D['has_fe'].sum())} with FE")


if __name__ == "__main__":
    merge(sys.argv[1], sys.argv[2:])
