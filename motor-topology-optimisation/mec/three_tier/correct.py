# -*- coding: utf-8 -*-
"""
Three-tier MEC: global residual correction of the lumped MEC, learnt across designs (instead of a per-design tier-2 fit).

  dataset  (CPU node, many workers): for N designs of a labels folder (mec_v1: x + 8 x 8 meshed psi maps) run tier 1 + the
           uncalibrated lumped MEC on the same grid and store the lumped maps and topology-free graph features
      python -m mec.three_tier.correct dataset results/mec_v1 --n 3000 --workers 250 --out results/lumped_ds
  train    gradient-boosted residual model psi_meshed - psi_lumped per operating point; split by design; reports the torque
           errors on held-out designs (same metrics as validate_opt) for: lumped uncalibrated, lumped + correction
           (TOPOLOGY-FREE features: only quantities the lumped model computes from the image), and a parametric reference
           model on the 19 opt variables (not available for decoded images), with a learning curve over n_train
      python -m mec.three_tier.correct train results/lumped_ds
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from os.path import dirname, abspath, join, basename

import numpy as np

ROOT = dirname(dirname(dirname(abspath(__file__))))
sys.path.insert(0, ROOT)
from mec.opt_bridge import label_maps  # noqa: E402


# ----------------------------------------------------------------------------------------------------------- dataset
def graph_features(G, L):
    """topology-free scalars of the tier-1 graph (no opt parameters)"""
    E = G.edges
    br = [e for e in E if e["kind"] == "bridge"]
    mg = [e for e in E if e["kind"] == "magnet"]
    lk = [e for e in E if e["kind"] == "leak"]
    wb = np.array([e["w"] for e in br]) if br else np.zeros(1)
    lb = np.array([e["l"] for e in br]) if br else np.ones(1)
    return dict(n_bridge=len(br), w_bridge_sum=float(wb.sum()), w_bridge_min=float(wb.min()),
                w_over_l_sum=float((wb / lb).sum()),
                n_mag=len(mg), mag_w_sum=float(sum(e["w"] for e in mg)),
                mag_t_mean=float(np.mean([e["t"] for e in mg])) if mg else 0.0,
                mag_flux_cap=float(sum(e["Br"] * e["w"] for e in mg)),
                leak_perm=float(sum(e["L"] / e["d"] for e in lk)) if lk else 0.0,
                n_nodes=len(G.nodes))


def one(path):
    from mec.opt_bridge import design_mec
    from mec.lumped import rotor_graph, stator_graph, LumpedMEC
    d = json.load(open(path))
    if label_maps(d) is None:
        return None
    e = label_maps(d)
    try:
        t0 = time.time()
        M = design_mec(d["x"])
        G = rotor_graph(M)
        stator_graph(G, M)
        L = LumpedMEC(G, M)
        pm = L.calibrate()
        Id, Iq = np.array(e["Id"]), np.array(e["Iq"])
        PDl, PQl = np.zeros((len(Iq), len(Id))), np.zeros((len(Iq), len(Id)))
        for a, iq in enumerate(Iq):
            for b, idd in enumerate(Id):
                q = L.point(idd, iq)
                PDl[a, b], PQl[a, b] = q["psi_d"], q["psi_q"]
        return dict(key=d.get("key", basename(path)[:-5]), x=d["x"], Id=Id.tolist(), Iq=Iq.tolist(),
                    psi_d_mesh=e["psi_d"], psi_q_mesh=e["psi_q"], psi_d_lump=PDl.tolist(), psi_q_lump=PQl.tolist(),
                    psi_m_lump=float(pm), p=int(M.p), feat=graph_features(G, L), t=time.time() - t0)
    except Exception as ex:
        return dict(key=d.get("key", basename(path)[:-5]), error=repr(ex))


def dataset(folder, n, workers, out, seed=0):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(join(folder, "mec", "*.json")))
    rng = np.random.default_rng(seed)
    pick = []
    for i in rng.permutation(len(files)):
        k = basename(files[i])[:-5]
        if os.path.exists(join(out, k + ".json")):
            continue
        try:
            d = json.load(open(files[i]))
        except Exception:
            continue
        if d.get("ok_geom", True) and label_maps(d) is not None:
            pick.append(files[i])
        if len(pick) >= n:
            break
    print(f"{len(pick)} designs to run ({len(files)} label files)", flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    ok = bad = 0
    with Pool(workers) as P:
        for r in P.imap_unordered(one, pick, chunksize=1):
            if r is None:
                continue
            if "error" in r:
                bad += 1
                json.dump(r, open(join(out, r["key"] + ".err.json"), "w"))
            else:
                ok += 1
                json.dump(r, open(join(out, r["key"] + ".json"), "w"))
            if (ok + bad) % 100 == 0:
                print(f"  {ok + bad} / {len(pick)} done ({bad} failed), {time.time() - t0:.0f} s", flush=True)
    print(f"dataset: {ok} ok, {bad} failed, {time.time() - t0:.0f} s -> {out}", flush=True)


# ----------------------------------------------------------------------------------------------------------- train
FEAT_KEYS = ("n_bridge", "w_bridge_sum", "w_bridge_min", "w_over_l_sum", "n_mag", "mag_w_sum", "mag_t_mean", "mag_flux_cap",
             "leak_perm", "n_nodes")


def load(folder):
    R = []
    for f in sorted(glob.glob(join(folder, "*.json"))):
        if f.endswith(".err.json"):
            continue
        R.append(json.load(open(f)))
    return R


def rows(R, mode):
    """per operating point: features, targets (meshed - lumped psi_d, psi_q), design index"""
    X, Y, D = [], [], []
    for k, r in enumerate(R):
        Id, Iq = np.array(r["Id"]), np.array(r["Iq"])
        PDl, PQl = np.array(r["psi_d_lump"]), np.array(r["psi_q_lump"])
        PDm, PQm = np.array(r["psi_d_mesh"]), np.array(r["psi_q_mesh"])
        a0 = int(np.argmin(np.abs(Iq)))                        # lowest Iq row, Id = 0 column -> psi_d(0, ~0)
        bq = int(np.argmax(Iq))
        b0 = int(np.argmin(np.abs(Id)))
        g_l = [r["psi_m_lump"], PQl[bq, b0], PDl[a0, 0], PQl[bq, 0]]   # global lumped map anchors
        fe = [r["feat"][q] for q in FEAT_KEYS]
        for a, iq in enumerate(Iq):
            for b, idd in enumerate(Id):
                if mode == "param":
                    f = list(r["x"].values()) + [idd, iq]
                else:
                    f = [idd, iq, PDl[a, b], PQl[a, b]] + g_l + fe
                    if mode in ("anchor_oc", "anchor_oc_q"):        # meshed solve(s) per design as inputs
                        f += [PDm[a0, b0], PDm[a0, b0] - PDl[a0, b0]]
                    if mode == "anchor_oc_q":
                        f += [PDm[bq, b0], PQm[bq, b0], PDm[bq, b0] - PDl[bq, b0], PQm[bq, b0] - PQl[bq, b0]]
                X.append(f)
                if mode == "param":
                    Y.append([PDm[a, b], PQm[a, b]])
                else:
                    Y.append([PDm[a, b] - PDl[a, b], PQm[a, b] - PQl[a, b]])
                D.append(k)
    return np.array(X, float), np.array(Y, float), np.array(D)


def torque_metrics(R, idx, PD, PQ):
    """same metrics as validate_opt over the designs idx; PD, PQ: predicted maps per design"""
    from scipy.stats import spearmanr
    meds, maxs, means, tpm, tpp = [], [], [], [], []
    for k, (pd_, pq_) in zip(idx, zip(PD, PQ)):
        r = R[k]
        Id, Iq = np.array(r["Id"]), np.array(r["Iq"])
        ID, IQ = np.meshgrid(Id, Iq)
        p = r["p"]
        Tm = 1.5 * p * (np.array(r["psi_d_mesh"]) * IQ - np.array(r["psi_q_mesh"]) * ID)
        Tp = 1.5 * p * (pd_ * IQ - pq_ * ID)
        sel = (np.hypot(ID, IQ) <= 300 + 1e-9)
        big = sel & (np.abs(Tm) > 50)
        e = Tp[big] / Tm[big] - 1
        meds.append(np.median(np.abs(e)))
        maxs.append(np.max(np.abs(e)))
        means.append(np.mean(e))
        tpm.append(Tm[sel].max())
        tpp.append(Tp[sel].max())
    return dict(med=100 * np.median(meds), max_med=100 * np.median(maxs), worst=100 * np.max(maxs),
                bias_spread=100 * np.std(means), spearman=float(spearmanr(tpm, tpp).correlation))


def train(folder, seed=0, n_trains=(100, 300, 1000, None)):
    from sklearn.ensemble import HistGradientBoostingRegressor
    R = load(folder)
    nD = len(R)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nD)
    n_test = max(int(0.2 * nD), 1)
    test, pool = perm[:n_test], perm[n_test:]
    print(f"{nD} designs: {len(pool)} train pool, {n_test} test", flush=True)

    def maps_of(k, flat):
        r = R[k]
        sh = (len(r["Iq"]), len(r["Id"]))
        return flat[:, 0].reshape(sh), flat[:, 1].reshape(sh)

    unc = torque_metrics(R, test, [np.array(R[k]["psi_d_lump"]) for k in test], [np.array(R[k]["psi_q_lump"]) for k in test])
    print(f"[lumped uncalibrated] {fmt(unc)}", flush=True)
    for mode in ("lumped", "param"):
        Xa, Ya, Da = rows(R, mode)
        for nt in n_trains:
            tr = pool if nt is None else pool[:min(nt, len(pool))]
            m_tr = np.isin(Da, tr)
            models = [HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                                    l2_regularization=1e-3, random_state=seed).fit(Xa[m_tr], Ya[m_tr, j])
                      for j in range(2)]
            PD, PQ = [], []
            for k in test:
                m = Da == k
                pred = np.c_[models[0].predict(Xa[m]), models[1].predict(Xa[m])]
                if mode == "lumped":
                    pred = pred + np.c_[np.array(R[k]["psi_d_lump"]).ravel(), np.array(R[k]["psi_q_lump"]).ravel()]
                pd_, pq_ = maps_of(k, pred)
                PD.append(pd_)
                PQ.append(pq_)
            res = torque_metrics(R, test, PD, PQ)
            tag = "lumped + correction (topology-free)" if mode == "lumped" else "parametric surrogate (19 opt variables)"
            print(f"[{tag}, n_train {len(tr)}] {fmt(res)}", flush=True)


# ----------------------------------------------------------------------------------------------------------- diagnose
def design_errors(r, pd_, pq_):
    """torque errors of one design on |I| <= 300 A, T > 50 Nm: relative [%] and absolute [Nm] at every point"""
    Id, Iq = np.array(r["Id"]), np.array(r["Iq"])
    ID, IQ = np.meshgrid(Id, Iq)
    p = r["p"]
    Tm = 1.5 * p * (np.array(r["psi_d_mesh"]) * IQ - np.array(r["psi_q_mesh"]) * ID)
    Tp = 1.5 * p * (pd_ * IQ - pq_ * ID)
    big = (np.hypot(ID, IQ) <= 300 + 1e-9) & (np.abs(Tm) > 50)
    return ID[big], IQ[big], Tm[big], 100 * (Tp[big] / Tm[big] - 1), Tp[big] - Tm[big]


def diagnose(folder, seed=0, n_bag=5, out=None):
    """where are the designs with max torque error > 5 % after the correction? + ensemble spread as an error flag"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    R = load(folder)
    nD = len(R)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nD)
    n_test = max(int(0.2 * nD), 1)
    test, pool = perm[:n_test], perm[n_test:]
    Xa, Ya, Da = rows(R, "lumped")
    m_tr = np.isin(Da, pool)
    kw = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1e-3)
    models = [HistGradientBoostingRegressor(random_state=seed, **kw).fit(Xa[m_tr], Ya[m_tr, j]) for j in range(2)]
    # bagged ensemble over designs for the spread
    bags = []
    for b in range(n_bag):
        sub = rng.choice(pool, len(pool), replace=True)
        w = np.bincount(np.searchsorted(np.sort(pool), sub), minlength=len(pool))   # design multiplicity
        wd = np.zeros(nD); wd[np.sort(pool)] = w
        sw = wd[Da[m_tr]]
        bags.append([HistGradientBoostingRegressor(random_state=seed + 1 + b, **kw).fit(Xa[m_tr], Ya[m_tr, j], sample_weight=sw)
                     for j in range(2)])
    rows_out = []
    for k in test:
        r = R[k]
        m = Da == k
        sh = (len(r["Iq"]), len(r["Id"]))
        PDl, PQl = np.array(r["psi_d_lump"]), np.array(r["psi_q_lump"])
        pd_ = PDl + models[0].predict(Xa[m]).reshape(sh)
        pq_ = PQl + models[1].predict(Xa[m]).reshape(sh)
        ens = [(PDl + b[0].predict(Xa[m]).reshape(sh), PQl + b[1].predict(Xa[m]).reshape(sh)) for b in bags]
        ID, IQ, Tm, e, eabs = design_errors(r, pd_, pq_)
        _, _, _, e_u, _ = design_errors(r, PDl, PQl)
        Te = np.array([design_errors(r, a, b)[2] * (1 + design_errors(r, a, b)[3] / 100) for a, b in ens])
        spread = 100 * np.max(Te.std(axis=0) / np.abs(Tm)) if len(Tm) else 0.0
        if len(e) == 0:
            continue
        i = int(np.argmax(np.abs(e)))
        a0 = int(np.argmin(np.abs(np.array(r["Iq"]))))
        b0 = int(np.argmin(np.abs(np.array(r["Id"]))))
        psim_mesh = np.array(r["psi_d_mesh"])[a0, b0]
        rows_out.append(dict(key=r["key"], max_e=float(np.abs(e).max()), med_e=float(np.median(np.abs(e))),
                             max_e_unc=float(np.abs(e_u).max()), max_abs_Nm=float(np.abs(eabs).max()),
                             Id_at=float(ID[i]), Iq_at=float(IQ[i]), T_at=float(Tm[i]), Tmax=float(Tm.max()),
                             n_pts=int(len(e)), psim_err=float(100 * (r["psi_m_lump"] / psim_mesh - 1)) if psim_mesh else np.nan,
                             spread=float(spread), **{f"f_{q}": r["feat"][q] for q in FEAT_KEYS},
                             **{f"x_{q}": v for q, v in r["x"].items()}))
    import pandas as pd
    T = pd.DataFrame(rows_out).sort_values("max_e", ascending=False)
    if out:
        T.to_csv(out, index=False)
    n = len(T)
    print(f"{n} test designs; corrected max torque error per design (|I|<=300 A, T>50 Nm):")
    for th in (2, 3, 5, 10, 20):
        print(f"  > {th:>2} %: {(T.max_e > th).sum():4d} designs ({100 * (T.max_e > th).mean():.1f} %)   "
              f"[uncorrected {(T.max_e_unc > th).sum()}]")
    print(f"  percentiles of max error: p50 {T.max_e.quantile(.5):.2f}, p90 {T.max_e.quantile(.9):.2f}, p95 {T.max_e.quantile(.95):.2f}, "
          f"p99 {T.max_e.quantile(.99):.2f} %")
    bad = T[T.max_e > 5]
    good = T[T.max_e <= 5]
    print(f"\nworst 15 designs:")
    cols = ["key", "max_e", "max_e_unc", "med_e", "max_abs_Nm", "Id_at", "Iq_at", "T_at", "Tmax", "psim_err", "spread",
            "f_n_bridge", "f_w_bridge_min", "f_n_nodes"]
    print(T[cols].head(15).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if len(bad):
        print(f"\nwhere the max error sits (designs > 5 %): T at the max point median {bad.T_at.median():.0f} Nm "
              f"(T>50..80 Nm: {(bad.T_at < 80).mean() * 100:.0f} %), |I| median {np.hypot(bad.Id_at, bad.Iq_at).median():.0f} A, "
              f"Id median {bad.Id_at.median():.0f} A, max abs error median {bad.max_abs_Nm.median():.1f} Nm")
        print(f"  |psi_m error| median: >5 % designs {bad.psim_err.abs().median():.1f} %, others {good.psim_err.abs().median():.1f} %")
        print("  feature / variable medians, > 5 % vs <= 5 % (Spearman with max_e):")
        for c in [c for c in T.columns if c.startswith(("f_", "x_"))]:
            rho = spearmanr(T[c], T.max_e).correlation
            if np.isfinite(rho) and abs(rho) >= 0.15:
                print(f"    {c:22s} {bad[c].median():10.4g} vs {good[c].median():10.4g}   rho {rho:+.2f}")
    # ensemble spread as a flag: route the top q % by spread to the meshed MEC
    print("\nflag by ensemble spread -> meshed MEC for the flagged designs:")
    rho = spearmanr(T.spread, T.max_e).correlation
    print(f"  Spearman(spread, max error) {rho:+.2f}")
    for q in (5, 10, 20, 30):
        thr = T.spread.quantile(1 - q / 100)
        keep = T[T.spread < thr]
        caught = (T[T.spread >= thr].max_e > 5).sum()
        print(f"  flag top {q:2d} %: catches {caught} / {(T.max_e > 5).sum()} designs > 5 %; unflagged worst {keep.max_e.max():.1f} %, "
              f"unflagged > 5 %: {(keep.max_e > 5).sum()}")


# ----------------------------------------------------------------------------------------------------------- anchors
def anchors(folder, seed=0):
    """meshed anchor points per design as extra inputs (open circuit; + one high-current q-axis point), taken from the
    meshed label map (= what one / two meshed solves per design would give), and a psi_m gate: designs whose lumped psi_m
    deviates from the meshed one by more than thr go to the full meshed map (counted as exact)"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    R = load(folder)
    nD = len(R)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nD)
    n_test = max(int(0.2 * nD), 1)
    test, pool = perm[:n_test], perm[n_test:]
    print(f"{nD} designs: {len(pool)} train, {n_test} test", flush=True)
    psim_err = {}
    for k in test:
        r = R[k]
        a0 = int(np.argmin(np.abs(np.array(r["Iq"])))); b0 = int(np.argmin(np.abs(np.array(r["Id"]))))
        pm = np.array(r["psi_d_mesh"])[a0, b0]
        psim_err[k] = 100 * abs(np.array(r["psi_d_lump"])[a0, b0] / pm - 1) if pm else np.inf
    kw = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1e-3, random_state=seed)
    for mode, tag in (("lumped", "correction, no meshed solve"), ("anchor_oc", "correction + 1 meshed solve (open circuit)"),
                      ("anchor_oc_q", "correction + 2 meshed solves (open circuit, Id 0 / Iq max)")):
        Xa, Ya, Da = rows(R, mode)
        m_tr = np.isin(Da, pool)
        models = [HistGradientBoostingRegressor(**kw).fit(Xa[m_tr], Ya[m_tr, j]) for j in range(2)]
        mx = {}
        for k in test:
            r = R[k]
            m = Da == k
            sh = (len(r["Iq"]), len(r["Id"]))
            pd_ = np.array(r["psi_d_lump"]) + models[0].predict(Xa[m]).reshape(sh)
            pq_ = np.array(r["psi_q_lump"]) + models[1].predict(Xa[m]).reshape(sh)
            e = design_errors(r, pd_, pq_)[3]
            mx[k] = float(np.abs(e).max()) if len(e) else 0.0
        v = np.array([mx[k] for k in test])
        print(f"\n[{tag}]  max error per design: p50 {np.median(v):.2f}, p90 {np.percentile(v, 90):.2f}, "
              f"p95 {np.percentile(v, 95):.2f}, worst {v.max():.1f} %; > 5 %: {(v > 5).sum()} ({100 * (v > 5).mean():.1f} %), "
              f"> 10 %: {(v > 10).sum()}", flush=True)
        if mode == "lumped":
            continue
        for thr in (2, 3, 5, 10):
            fb = np.array([psim_err[k] > thr for k in test])
            w = v[~fb] if (~fb).any() else np.zeros(1)
            print(f"   psi_m gate {thr:>2} % -> {fb.sum():3d} designs ({100 * fb.mean():4.1f} %) to the meshed map; rest: "
                  f"> 5 %: {(w > 5).sum()} ({100 * (w > 5).sum() / len(v):.1f} % of all), > 10 %: {(w > 10).sum()}, "
                  f"worst {w.max():.1f} %, p95 {np.percentile(w, 95):.2f} %", flush=True)


def fmt(m):
    return (f"torque |I|<=300 A, T>50 Nm: median of medians {m['med']:.2f} %, median of maxima {m['max_med']:.2f} %, "
            f"worst {m['worst']:.1f} %, bias spread {m['bias_spread']:.2f} %, Spearman peak T {m['spearman']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dataset")
    a.add_argument("folder")
    a.add_argument("--n", type=int, default=3000)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("train")
    b.add_argument("folder")
    b.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("diagnose")
    c.add_argument("folder")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=None)
    d_ = sub.add_parser("anchors")
    d_.add_argument("folder")
    d_.add_argument("--seed", type=int, default=0)
    x = ap.parse_args()
    if x.cmd == "dataset":
        dataset(x.folder, x.n, x.workers, x.out, x.seed)
    elif x.cmd == "anchors":
        anchors(x.folder, x.seed)
    elif x.cmd == "diagnose":
        diagnose(x.folder, x.seed, out=x.out)
    else:
        train(x.folder, x.seed)


if __name__ == "__main__":
    main()
