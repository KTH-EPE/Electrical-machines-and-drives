# -*- coding: utf-8 -*-
"""
Topology novelty of latent-search candidates vs the training families (no FE).

Signature of a rotor pole (pocket list, mm): rasterise all pockets on a 0.1 mm grid, label connected cavities
(8-neighbour), and describe each cavity by (crosses the d-axis, number of magnets inside). Pole signature = sorted tuple
of the cavity descriptors (+ layers = cavities on the d-axis ray). A candidate is "novel" if its signature does not occur
in the training dataset.

    python -m topo.novelty --data results/topo_v2 --runs results/topo_search_v2 results/topo_search1 results/topo_search_v3d
Output: topo/out/novelty/summary.txt, novelty.json, examples.png (if matplotlib).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import tarfile
from collections import Counter
from os.path import join, isdir, isfile

import numpy as np
from scipy import ndimage

H = 0.1  # mm


def _inside(px, py, poly):
    """ray casting, poly complex array (closed implicitly)"""
    x, y = poly.real, poly.imag
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    ins = np.zeros(px.shape, bool)
    for xa, ya, xb, yb in zip(x, y, x2, y2):
        c = ((ya > py) != (yb > py)) & (px < (xb - xa) * (py - ya) / (yb - ya + 1e-300) + xa)
        ins ^= c
    return ins


def signature(pk):
    """pk: list of (kind, complex polygon [mm], angle)"""
    polys = [(k, np.asarray(p, complex)) for k, p, _ in pk if len(p) >= 3]
    if not polys:
        return None
    allp = np.concatenate([p for _, p in polys])
    th_d = float(np.angle(np.sum(allp / np.abs(allp))))      # d-axis: mean direction of the pocket vertices
    x0, x1 = allp.real.min() - 2 * H, allp.real.max() + 2 * H
    y0, y1 = allp.imag.min() - 2 * H, allp.imag.max() + 2 * H
    gx, gy = np.meshgrid(np.arange(x0, x1, H), np.arange(y0, y1, H))
    cav = np.zeros(gx.shape, bool)
    mag_masks = []
    for k, p in polys:
        m = _inside(gx, gy, p)
        cav |= m
        if k == "magnet":
            mag_masks.append(m)
    lab, n = ndimage.label(cav, structure=np.ones((3, 3)))
    # d-axis ray samples
    r = np.abs(allp)
    rr = np.arange(r.min() - 1, r.max() + 1, H / 2)
    rx, ry = rr * np.cos(th_d), rr * np.sin(th_d)
    ix = np.clip(((rx - x0) / H).astype(int), 0, gx.shape[1] - 1)
    iy = np.clip(((ry - y0) / H).astype(int), 0, gx.shape[0] - 1)
    on_d = set(int(v) for v in np.unique(lab[iy, ix]) if v > 0)
    desc = []
    for c in range(1, n + 1):
        nm = sum(1 for m in mag_masks if (lab[m] == c).sum() > 0.5 * m.sum())
        desc.append((int(c in on_d), nm))
    return dict(sig=tuple(sorted(desc)), layers=len(on_d), n_cav=n, n_mag=len(mag_masks))


def _from_json(L):
    return [(k, np.array([complex(*q) for q in p]), a) for k, p, a in L]


def dataset_designs(folder):
    """yield (family, pockets) from <folder>/designs/*.json or a designs tar"""
    files = sorted(glob.glob(join(folder, "designs", "*.json")))
    if files:
        for f in files:
            D = json.load(open(f))
            yield D.get("family", "?"), _from_json(D["pockets"])
        return
    for t in glob.glob(join(folder, "designs*.tar*")) + glob.glob(join(folder, "*.tar*")):
        with tarfile.open(t) as T:
            for m in T:
                if m.name.endswith(".json") and "designs" in m.name:
                    D = json.load(T.extractfile(m))
                    if "pockets" in D:
                        yield D.get("family", "?"), _from_json(D["pockets"])
        return


def run_records(run):
    files = sorted(glob.glob(join(run, "gen_*.json"))) + sorted(glob.glob(join(run, "*_gen_*.json")))
    seen = set()
    for f in files:
        for r in json.load(open(f))["recs"]:
            if "pockets" not in r:
                continue
            key = tuple(np.round(r["v"], 6)) if "v" in r else (f, len(seen))
            if key in seen:
                continue
            seen.add(key)
            yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["results/topo_v2"])
    ap.add_argument("--runs", nargs="+", default=["results/topo_search_v2"])
    ap.add_argument("--out", default="topo/out/novelty")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    from multiprocessing import Pool
    P = Pool(a.workers)
    os.makedirs(a.out, exist_ok=True)
    lines, res = [], dict(data={}, runs={})
    train = Counter()
    for d in a.data:
        fam_sig = {}
        nd = 0
        DD = list(dataset_designs(d))
        SS = P.map(signature, [pk for _, pk in DD], chunksize=16)
        for (fam, pk), s in zip(DD, SS):
            if s is None:
                continue
            train[s["sig"]] += 1
            fam_sig.setdefault(fam, Counter())[s["sig"]] += 1
            nd += 1
        lines.append(f"dataset {d}: {nd} designs, {len(fam_sig)} families")
        for fam, c in sorted(fam_sig.items()):
            from topo.families2 import LABEL
            lines.append(f"  {LABEL.get(fam, fam):10s} {sum(c.values()):5d} designs, signatures: "
                         + ", ".join(f"{k}x{v}" for k, v in c.most_common(4)))
        res["data"][d] = {fam: {str(k): v for k, v in c.items()} for fam, c in fam_sig.items()}
    lines.append(f"training signatures: {len(train)}")
    examples = []
    for run in a.runs:
        if not isdir(run):
            lines.append(f"run {run}: missing"); continue
        n = nov = feas = feas_nov = 0
        cn = Counter()
        RR = list(run_records(run))
        SS = P.map(signature, [_from_json(r["pockets"]) for r in RR], chunksize=16)
        for r, s in zip(RR, SS):
            if s is None:
                continue
            n += 1
            ok = r.get("cv", 1) == 0 and r.get("stage") == "ok"
            feas += ok
            if s["sig"] not in train:
                nov += 1; feas_nov += ok; cn[s["sig"]] += 1
                if len(examples) < 12 and (ok or len(examples) < 6):
                    examples.append((run, s, r))
        lines.append(f"run {run}: {n} unique candidates with pockets, {feas} feasible; "
                     f"novel signature {nov} ({100 * nov / max(n, 1):.1f} %), novel and feasible {feas_nov}")
        for k, v in cn.most_common(8):
            lines.append(f"    novel {k} x{v}")
        res["runs"][run] = dict(n=n, feasible=feas, novel=nov, novel_feasible=feas_nov,
                                novel_sigs={str(k): v for k, v in cn.items()})
    open(join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(join(a.out, "novelty.json"), "w"), indent=1)
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if examples:
            k = len(examples)
            fig, axs = plt.subplots(int(np.ceil(k / 4)), 4, figsize=(12, 3 * np.ceil(k / 4)), squeeze=False)
            for ax, (run, s, r) in zip(axs.flat, examples):
                for kind, p, _ in _from_json(r["pockets"]):
                    q = np.r_[p, p[:1]]
                    ax.fill(q.real, q.imag, color="tab:red" if kind == "magnet" else "0.8", ec="k", lw=0.5)
                ax.set_aspect("equal"); ax.axis("off")
                ax.set_title(f"{os.path.basename(run)} cv {r.get('cv', 0):.2g}\n{s['sig']}", fontsize=7)
            for ax in list(axs.flat)[k:]:
                ax.axis("off")
            fig.tight_layout(); fig.savefig(join(a.out, "examples.png"), dpi=120)
    except Exception as e:
        print("no figure:", e)


if __name__ == "__main__":
    main()
