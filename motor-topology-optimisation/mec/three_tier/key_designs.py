# -*- coding: utf-8 -*-
"""
Key designs (opt_run2 Pareto front + v2A / v2B): T_max at the current limit and base speed with every model, against
the in-house FE of the optimiser (reference) and the meshed MEC.

Per design the winding and length of the optimiser are kept (Nt, a, L, R, I_lim from the eval); every model only
replaces the psi_d, psi_q, T maps (same 8 x 8 reference grid, Nt 11 / a 8, L 116 mm):
  T_max  = max torque at I <= I_lim, low speed (1 000 rpm, voltage not binding)          IPOPT (opt.evaluate.Sizing)
  n_b    = speed where that operating point reaches U_max (1200 V)
  I(T_req) = MTPA current for the torque the optimiser required (0-100 km/h) -> current-limit margin
Models: FE (reference), meshed MEC (coarse, mec_v1 label or computed), lumped uncalibrated, lumped + global correction
(trained on results/lumped_ds without these designs), lumped + correction + 2 meshed anchor solves.

  python -m mec.three_tier.key_designs results/opt_run2 --labels results/mec_v1 --ds results/lumped_ds --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from os.path import dirname, abspath, join, isfile

import numpy as np

ROOT = dirname(dirname(dirname(abspath(__file__))))
sys.path.insert(0, ROOT)
from mec.opt_bridge import label_maps  # noqa: E402


def _maps(args):
    """meshed (label or computed) and uncalibrated lumped maps of one design, record in the lumped_ds format"""
    key, x, labels = args
    from mec.opt_bridge import design_mec, mec_maps
    from mec.lumped import rotor_graph, stator_graph, LumpedMEC
    from mec.three_tier.correct import graph_features
    t0 = time.time()
    e = None
    lf = join(labels, "mec", key + ".json") if labels else None
    if lf and isfile(lf):
        d = json.load(open(lf))
        e = label_maps(d)
    src = "label"
    if e is None:
        e = mec_maps(x)
        src = "computed"
    M = design_mec(x)
    G = rotor_graph(M, verbose=False)
    stator_graph(G, M)
    L = LumpedMEC(G, M)
    pm = L.calibrate()
    Id, Iq = np.array(e["Id"]), np.array(e["Iq"])
    PDl, PQl = np.zeros((len(Iq), len(Id))), np.zeros((len(Iq), len(Id)))
    for a, iq in enumerate(Iq):
        for b, idd in enumerate(Id):
            q = L.point(idd, iq)
            PDl[a, b], PQl[a, b] = q["psi_d"], q["psi_q"]
    return dict(key=key, x=x, Id=Id.tolist(), Iq=Iq.tolist(), psi_d_mesh=e["psi_d"], psi_q_mesh=e["psi_q"],
                psi_d_lump=PDl.tolist(), psi_q_lump=PQl.tolist(), psi_m_lump=float(pm), p=int(M.p),
                feat=graph_features(G, L), mesh_src=src, t=time.time() - t0)


def corrected(train_R, recs, mode, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from mec.three_tier.correct import rows
    Xa, Ya, _ = rows(train_R, mode)
    kw = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1e-3, random_state=seed)
    models = [HistGradientBoostingRegressor(**kw).fit(Xa, Ya[:, j]) for j in range(2)]
    out = []
    for r in recs:
        X, _, _ = rows([r], mode)
        sh = (len(r["Iq"]), len(r["Id"]))
        out.append((np.array(r["psi_d_lump"]) + models[0].predict(X).reshape(sh),
                    np.array(r["psi_q_lump"]) + models[1].predict(X).reshape(sh)))
    return out


def envelope(sec, info, pd_, pq_, T_=None, p=4):
    """T_max at I_lim (1 000 rpm), base speed of that point, MTPA current for T_req; maps replaced in sec"""
    from opt.evaluate import Sizing, C
    s = dict(sec)
    Id, Iq = np.array(sec["Id"]), np.array(sec["Iq"])
    ID, IQ = np.meshgrid(Id, Iq)
    s["psi_d"], s["psi_q"] = np.asarray(pd_).tolist(), np.asarray(pq_).tolist()
    s["T"] = (np.asarray(T_) if T_ is not None else 1.5 * p * (np.asarray(pd_) * IQ - np.asarray(pq_) * ID)).tolist()
    sz = Sizing(s)
    kN = (info["Nt"] / info["a"]) / (C["Nt0"] / C["a0"])
    kL = info["L"] / C["L0"]
    R = kN ** 2 * (sz.st["R_act0"] * kL + sz.st["R_ew0"])
    r = sz.opt_point(1000.0, kN, kL, R, info["I_lim"])
    if r is None:
        return None
    v = [r["id_ref"], r["iq_ref"]]
    pd0, pq0 = float(sz.f_pd(v)[0]), float(sz.f_pq(v)[0])
    nb = sz.base_speed(kN, kL, v, pd0, pq0, R)
    m = sz.mtpa_at(info["T_req"] / kL) if info.get("T_req") else None
    I_req = m["i"] / kN if m else np.nan
    nb_req = sz.base_speed(kN, kL, (m["id"], m["iq"]), m["pd"], m["pq"], R) if m else np.nan
    return dict(T_max=r["T"], I=r["I"], n_b=nb, I_req=I_req, n_b_req=nb_req)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--labels", default="results/mec_v1")
    ap.add_argument("--ds", default="results/lumped_ds")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--extra", nargs="*", default=["opt/designs/KTH_IPMSM_v2A.json", "opt/designs/KTH_IPMSM_v2B.json"])
    ap.add_argument("--out", default="results/key_designs")
    a = ap.parse_args()
    from opt.pareto import load, pareto
    from mec.three_tier.correct import load as load_ds
    df = load(a.run)
    P = pareto(df).sort_values("L")
    keys = list(P.key)
    tags = {k: f"P{i + 1}" for i, k in enumerate(keys)}
    for f in a.extra:
        d = json.load(open(f))
        k = d["source"].split()[-1]
        nm = os.path.basename(f)[:-5].replace("KTH_IPMSM_", "")
        if k not in keys:
            keys.append(k)
        tags[k] = tags.get(k, "") + ("/" if k in tags else "") + nm
    print(f"{len(keys)} key designs: " + ", ".join(f"{tags[k]} {k[:8]}" for k in keys), flush=True)
    E = {k: json.load(open(join(a.run, "evals", k + ".json"))) for k in keys}
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(min(a.workers, len(keys))) as Pl:
        recs = Pl.map(_maps, [(k, E[k]["x"], a.labels) for k in keys], chunksize=1)
    print(f"maps: {time.time() - t0:.0f} s ({sum(r['mesh_src'] == 'computed' for r in recs)} meshed maps computed)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for r in recs:
        json.dump(r, open(join(a.out, r["key"] + ".json"), "w"))
    train = [r for r in load_ds(a.ds) if r["key"] not in set(keys)]
    print(f"correction trained on {len(train)} designs (key designs excluded)", flush=True)
    corr = corrected(train, recs, "lumped")
    corr2 = corrected(train, recs, "anchor_oc_q")
    models = ["FE", "meshed", "lumped", "lumped+corr", "lumped+corr+2 meshed"]
    res = {}
    for i, (k, r) in enumerate(zip(keys, recs)):
        sec, info = E[k]["sec"], E[k]["info"]
        maps = {"FE": (sec["psi_d"], sec["psi_q"], sec["T"]),
                "meshed": (r["psi_d_mesh"], r["psi_q_mesh"], None),
                "lumped": (r["psi_d_lump"], r["psi_q_lump"], None),
                "lumped+corr": (corr[i][0], corr[i][1], None),
                "lumped+corr+2 meshed": (corr2[i][0], corr2[i][1], None)}
        res[k] = {m: envelope(sec, info, *maps[m]) for m in models}
        res[k]["info"] = dict(L=info["L"], Nt=info["Nt"], a=info["a"], I_lim=info["I_lim"], n_b=info.get("n_b"),
                              T_req=info.get("T_req"), T_max=info.get("T_max"))
    json.dump(res, open(join(a.out, "envelope.json"), "w"), indent=1, default=float)
    # ---- tables
    print("\nT_max at I_lim [Nm] and base speed [rpm] (FE = optimiser reference); model columns: dT % / dn_b rpm")
    hdr = f"{'design':12s} {'L':>5s} {'I_lim':>6s} {'FE T':>7s} {'FE n_b':>7s} " + " ".join(f"{m:>17s}" for m in models[1:])
    print(hdr)
    err = {m: ([], []) for m in models[1:]}
    for k in keys:
        f = res[k]["FE"]
        if f is None:
            print(f"{tags[k]:12s} FE envelope failed")
            continue
        line = f"{tags[k]:12s} {res[k]['info']['L']:5.1f} {res[k]['info']['I_lim']:6.1f} {f['T_max']:7.1f} {f['n_b']:7.0f} "
        for m in models[1:]:
            g = res[k][m]
            if g is None:
                line += f"{'failed':>17s} "
                continue
            dT, dn = 100 * (g["T_max"] / f["T_max"] - 1), g["n_b"] - f["n_b"]
            err[m][0].append(dT); err[m][1].append(dn)
            line += f"{dT:+7.2f} % {dn:+6.0f}  "
        print(line, flush=True)
    print("\nsummary over the key designs: |dT_max| median / max [%], |dn_b| median / max [rpm]")
    for m in models[1:]:
        t, n = np.abs(err[m][0]), np.abs(err[m][1])
        if len(t):
            print(f"  {m:22s} T_max {np.median(t):5.2f} / {t.max():5.2f} %   n_b {np.median(n):5.0f} / {n.max():5.0f} rpm "
                  f"({100 * np.median(n) / 8448:.1f} / {100 * n.max() / 8448:.1f} %)")
    print("\nMTPA current for the required torque (0-100 km/h) [A pk], limit 282.8 A:")
    for k in keys:
        print(f"  {tags[k]:12s} " + "  ".join(f"{m} {res[k][m]['I_req']:.0f}" if res[k][m] else f"{m} -" for m in models))


if __name__ == "__main__":
    main()
