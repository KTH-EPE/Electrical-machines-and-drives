# -*- coding: utf-8 -*-
"""
Physics-aware surrogate of the cross-section FE (D5.5 AI framework).

Only the expensive step is learnt: evaluate.section (2-D FE: stress, dq maps, core-loss coefficients, demagnetisation)
for the 19 design variables. The sizing (scaling laws for L, Nt, a; IPOPT for MTPA, flux weakening and the KPI point;
vehicle model) stays physics: SurrogateSection.section(x) returns the same dict as evaluate.section, so
evaluate.objectives runs unchanged on it.

Models (scikit-learn, inputs scaled to [0, 1] by nsga2.BOUNDS):
  stress   MLP on log(sigma_ucl), all geometry-feasible samples
  inertia  MLP on J_rotor_per_m, m_rotor_fe_per_m (standardised)
  em       one vector per sample (psi_d, psi_q, T maps; asinh-scaled core-loss coefficients; demag margins (log),
           demag fractions (asinh 1e3 x); psi_d(-Id), psi_m150) -> standardise -> PCA (--var) -> MLP -> inverse
Magnet area, geometry checks and stator properties are exact (no FE needed).

Learning curve: add --n-train 250 / 500 / 1000 / 2000 ... (same test split) -> accuracy against the number of FE samples
Train / test:   python -m opt.surrogate train results/dataset_v1.npz --out results/surr_v1
                -> surr_v1.joblib, surr_v1_metrics.json, surr_v1_parity.png (test split, --test 0.2)
End to end (needs casadi; compares L, eta_KPI, feasibility from FE sections vs surrogate sections on the test split):
                python -m opt.surrogate e2e results/dataset_v1.npz results/surr_v1 --runs results/opt_run2 results/lhs_run1
"""
from __future__ import annotations

import argparse
import json
import sys
from os.path import join, dirname, abspath

import numpy as np

HERE = dirname(abspath(__file__))
sys.path.insert(0, dirname(HERE))

from opt.nsga2 import NAMES, LO, HI   # noqa: E402

DEM_FRAC_SCALE = 1e3


def xs(X):
    return (np.asarray(X, float) - LO) / (HI - LO)


# ---------------------------------------------------------------------------- EM vector <-> section fields
def em_layout(D):
    nq, nd = D["psi_d"].shape[1:]
    cq, cd = D["core_abc"].shape[1:3]
    nI = D["dem_negId"].shape[1]
    parts = [("psi_d", (nq, nd)), ("psi_q", (nq, nd)), ("T", (nq, nd)), ("core", (cq, cd, 3)),
             ("dem_negId_m", (nI,)), ("dem_mtpa_m", (nI,)), ("dem_negId_f", (nI,)), ("dem_mtpa_f", (nI,)),
             ("dem_psi_d_negId", (nI,)), ("dem_psi_m150", (1,))]
    return [(k, s, int(np.prod(s))) for k, s in parts]


def em_vector(D, idx):
    v = [D["psi_d"][idx].reshape(len(idx), -1), D["psi_q"][idx].reshape(len(idx), -1), D["T"][idx].reshape(len(idx), -1),
         np.arcsinh(D["core_abc"][idx].reshape(len(idx), -1)),
         np.log(D["dem_negId"][idx, :, 0]), np.log(D["dem_mtpa"][idx, :, 0]),
         np.arcsinh(DEM_FRAC_SCALE * D["dem_negId"][idx, :, 1]), np.arcsinh(DEM_FRAC_SCALE * D["dem_mtpa"][idx, :, 1]),
         D["dem_psi_d_negId"][idx], D["dem_psi_m150"][idx][:, None]]
    return np.hstack(v)


def em_fields(v, layout):
    out, i = {}, 0
    for k, s, n in layout:
        out[k] = v[i:i + n].reshape(s)
        i += n
    return out


# ---------------------------------------------------------------------------- training
def _mlp(hidden, seed, n=1000, max_iter=3000):
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", alpha=1e-4, learning_rate_init=2e-3,
                        max_iter=max_iter, early_stopping=n >= 200, validation_fraction=0.1, n_iter_no_change=50,
                        random_state=seed)


def fit(D, train_idx, hidden=(128, 128, 128), var=0.9995, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import TransformedTargetRegressor
    M = dict(names=NAMES, lo=LO.tolist(), hi=HI.tolist(), grids={k: D[k].tolist() for k in
                                                                   ("Id", "Iq", "core_Id", "core_Iq", "demag_I")})
    tr = np.asarray(train_idx)
    ok = tr[D["ok_geom"][tr] & np.isfinite(D["sigma_ucl_MPa"][tr])]
    M["stress"] = _mlp(hidden, seed, len(ok)).fit(xs(D["X"][ok]), np.log(D["sigma_ucl_MPa"][ok]))
    Y = np.c_[D["J_rotor_per_m"][ok], D["m_rotor_fe_per_m"][ok]]
    M["inertia"] = TransformedTargetRegressor(_mlp((64, 64), seed, len(ok)), transformer=StandardScaler()).fit(xs(D["X"][ok]), Y)
    em = tr[D["has_em"][tr]]
    V = em_vector(D, em)
    good = np.all(np.isfinite(V), axis=1)
    em, V = em[good], V[good]
    sc = StandardScaler().fit(V)
    pca = PCA(n_components=var, svd_solver="full").fit(sc.transform(V))
    Z = pca.transform(sc.transform(V))
    zsc = StandardScaler().fit(Z)
    M["em"] = dict(scaler=sc, pca=pca, zscaler=zsc, layout=em_layout(D),
                   mlp=_mlp(hidden, seed, len(em)).fit(xs(D["X"][em]), zsc.transform(Z)))
    M["n_train"] = dict(stress=int(len(ok)), em=int(len(em)), pca_components=int(pca.n_components_))
    return M


def predict_em(M, X):
    e = M["em"]
    X = np.atleast_2d(X)
    Z = e["zscaler"].inverse_transform(np.asarray(e["mlp"].predict(xs(X))).reshape(len(X), -1))
    return e["scaler"].inverse_transform(e["pca"].inverse_transform(Z))


def predict_stress(M, X):
    return np.exp(M["stress"].predict(xs(X)))


# ---------------------------------------------------------------------------- metrics
def metrics(M, D, test_idx):
    from scipy.stats import spearmanr
    te = np.asarray(test_idx)
    out = {}
    ok = te[D["ok_geom"][te] & np.isfinite(D["sigma_ucl_MPa"][te])]
    s, sh = D["sigma_ucl_MPa"][ok], predict_stress(M, D["X"][ok])
    lim = 336 / 1.1
    out["stress"] = dict(n=int(len(ok)), mape_pct=float(np.mean(np.abs(sh / s - 1)) * 100),
                         p95_pct=float(np.percentile(np.abs(sh / s - 1), 95) * 100),
                         spearman=float(spearmanr(s, sh)[0]),
                         feasible_agree_pct=float(np.mean((s <= lim) == (sh <= lim)) * 100))
    J, Jh = D["J_rotor_per_m"][ok], M["inertia"].predict(xs(D["X"][ok]))[:, 0]
    out["J_rotor"] = dict(mape_pct=float(np.mean(np.abs(Jh / J - 1)) * 100))
    em = te[D["has_em"][te]]
    V = em_vector(D, em)
    good = np.all(np.isfinite(V), axis=1)
    em, V = em[good], V[good]
    Vh = predict_em(M, D["X"][em])
    L = M["em"]["layout"]
    F = [em_fields(v, L) for v in V]
    Fh = [em_fields(v, L) for v in Vh]
    pick = lambda Fs, k: np.array([f[k] for f in Fs])
    r = {}
    for k, unit, sc in (("psi_d", "mWb", 1e3), ("psi_q", "mWb", 1e3), ("T", "Nm", 1.0)):
        a, b = pick(F, k) * sc, pick(Fh, k) * sc
        r[k] = dict(rmse=float(np.sqrt(np.mean((a - b) ** 2))), p95_abs=float(np.percentile(np.abs(a - b), 95)), unit=unit)
    Tm, Tmh = pick(F, "T").max(axis=(1, 2)), pick(Fh, "T").max(axis=(1, 2))
    r["T_max_grid"] = dict(mape_pct=float(np.mean(np.abs(Tmh / Tm - 1)) * 100), spearman=float(spearmanr(Tm, Tmh)[0]))
    pm, pmh = pick(F, "dem_psi_m150")[:, 0], pick(Fh, "dem_psi_m150")[:, 0]
    r["psi_m150"] = dict(mape_pct=float(np.mean(np.abs(pmh / pm - 1)) * 100), spearman=float(spearmanr(pm, pmh)[0]))
    c, ch = np.sinh(pick(F, "core")), np.sinh(pick(Fh, "core"))
    # core loss at a representative point: middle of the coarse grid, 717 Hz (10 753 rpm, 4 pole pairs)
    f = 10753 / 60 * 4
    P = lambda cc: cc[:, 1, 1, 0] * f + cc[:, 1, 1, 1] * f ** 2 + cc[:, 1, 1, 2] * f ** 1.5
    r["P_core_717Hz"] = dict(mape_pct=float(np.mean(np.abs(P(ch) / P(c) - 1)) * 100), spearman=float(spearmanr(P(c), P(ch))[0]))
    mg = np.exp(pick(F, "dem_negId_m")).min(1), np.exp(pick(Fh, "dem_negId_m")).min(1)
    r["demag_margin_negId_min"] = dict(mape_pct=float(np.mean(np.abs(mg[1] / mg[0] - 1)) * 100),
                                       spearman=float(spearmanr(*mg)[0]))
    r["n"] = int(len(em))
    out["em"] = r
    return out, dict(stress=(s, sh), T_max=(Tm, Tmh), psi_m=(pm, pmh), P_core=(P(c), P(ch)))


def parity_plot(pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = dict(stress="rotor stress [MPa]", T_max="max torque on grid [Nm]", psi_m="psi_m 150 C [Wb]",
                  P_core="core loss, 717 Hz [W]")
    fig, ax = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.2))
    for a, (k, (y, yh)) in zip(ax, pairs.items()):
        a.plot(y, yh, ".", ms=3, alpha=0.6)
        lo, hi = np.nanmin([y.min(), yh.min()]), np.nanmax([y.max(), yh.max()])
        a.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        a.set_xlabel("FE")
        a.set_ylabel("surrogate")
        a.set_title(labels.get(k, k), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------------- drop-in replacement of evaluate.section
class SurrogateSection:
    def __init__(self, path):
        import joblib
        self.M = joblib.load(path if path.endswith(".joblib") else path + ".joblib")
        self.g = {k: np.array(v) for k, v in self.M["grids"].items()}

    def section(self, x, skip_em_if=1.15):
        from opt import rotor_param as rp
        from opt import evaluate as ev
        x = dict(x)
        w_t, d_s = x.pop("w_t", ev.C["w_t0"]), x.pop("d_s", 0.0)
        xx = dict(x, w_t=w_t, d_s=d_s)
        res = dict(x=xx, ok_geom=False, surrogate=True)
        _, res["stator"] = ev.stator_props(w_t, d_s)
        g = rp.build(x)
        viol, meas = rp.checks(g)
        res["geom_viol"] = {k: float(v) for k, v in viol.items()}
        res["magnet_area_mm2"] = float(rp.magnet_area(g))
        if max(viol.values()) > 0:
            return res
        res["ok_geom"] = True
        X = np.array([[xx[k] for k in NAMES]])
        res["sigma_ucl_MPa"] = float(predict_stress(self.M, X)[0])
        J, m = self.M["inertia"].predict(xs(X))[0]
        res["J_rotor_per_m"], res["m_rotor_fe_per_m"] = float(J), float(m)
        if res["sigma_ucl_MPa"] * 1e6 > skip_em_if * ev.C["sigma_lim"]:
            return res
        f = em_fields(predict_em(self.M, X)[0], self.M["em"]["layout"])
        g_ = self.g
        res.update(Id=g_["Id"].tolist(), Iq=g_["Iq"].tolist(), psi_d=f["psi_d"].tolist(), psi_q=f["psi_q"].tolist(),
                   T=f["T"].tolist(), core_Id=g_["core_Id"].tolist(), core_Iq=g_["core_Iq"].tolist(),
                   core_abc=np.maximum(np.sinh(f["core"]), 0.0).tolist())
        fr = lambda a: np.maximum(np.sinh(a) / DEM_FRAC_SCALE, 0.0)
        res["demag"] = dict(I=g_["demag_I"].tolist(),
                            negId=np.c_[np.exp(f["dem_negId_m"]), fr(f["dem_negId_f"])].tolist(),
                            mtpa=np.c_[np.exp(f["dem_mtpa_m"]), fr(f["dem_mtpa_f"])].tolist(),
                            psi_d_negId=f["dem_psi_d_negId"].tolist(), psi_m150=float(f["dem_psi_m150"][0]))
        return res


# ---------------------------------------------------------------------------- CLI
def split(N, test, seed):
    rng = np.random.default_rng(seed)
    p = rng.permutation(N)
    n_te = int(round(test * N))
    return np.sort(p[n_te:]), np.sort(p[:n_te])


def cmd_train(a):
    import joblib
    D = dict(np.load(a.data))
    tr, te = split(len(D["X"]), a.test, a.seed)
    if a.lhs_test_only:                          # test on the space-filling part only (harder, unbiased)
        te = te[D["source"][te] == 1]
    if a.n_train:                                # learning curve: same test split, fewer training samples
        tr = np.sort(np.random.default_rng(a.seed + 1).permutation(tr)[: a.n_train])
    M = fit(D, tr, hidden=tuple(a.hidden), var=a.var, seed=a.seed)
    M["test_idx"] = te.tolist()
    joblib.dump(M, a.out + ".joblib")
    m, pairs = metrics(M, D, te)
    m["n_train"] = M["n_train"]
    json.dump(m, open(a.out + "_metrics.json", "w"), indent=1)
    parity_plot(pairs, a.out + "_parity.png")
    print(json.dumps(m, indent=1))


def cmd_e2e(a):
    """FE section vs surrogate section, both through evaluate.objectives (sizing with IPOPT) on the test split"""
    import glob
    import joblib
    from opt import evaluate as ev
    from opt.nsga2 import key_of
    D = dict(np.load(a.data))
    te = np.array(joblib.load(a.model + ".joblib")["test_idx"])
    te = te[np.isfinite(D["cv"][te])][: a.max]
    files = {}
    for fo in a.runs:
        for p in glob.glob(join(fo, "evals", "*.json")):
            files[p.split("/")[-1][:-5]] = p
    S = SurrogateSection(a.model)
    rows = []
    for i in te:
        k = key_of(D["X"][i])
        if k not in files:
            continue
        d = json.load(open(files[k]))
        f_fe, cv_fe = d["f"], d["cv"]
        f_s, cv_s, info_s = ev.objectives(S.section(d["x"]))
        rows.append(dict(key=k, L_fe=f_fe[0], L_s=f_s[0], cv_fe=cv_fe, cv_s=cv_s,
                         eta_fe=(d.get("info") or {}).get("eta_kpi"), eta_s=info_s.get("eta_kpi")))
    feas = np.array([[r["cv_fe"] == 0, r["cv_s"] == 0] for r in rows])
    both = [r for r in rows if r["cv_fe"] == 0 and r["cv_s"] == 0]
    out = dict(n=len(rows), feasibility_agree_pct=float(np.mean(feas[:, 0] == feas[:, 1]) * 100) if rows else None,
               false_feasible=int(np.sum(~feas[:, 0] & feas[:, 1])) if rows else None,
               false_infeasible=int(np.sum(feas[:, 0] & ~feas[:, 1])) if rows else None,
               L_mae_mm=float(np.mean([abs(r["L_s"] - r["L_fe"]) for r in both])) if both else None,
               eta_mae_pctpt=float(np.mean([abs(r["eta_s"] - r["eta_fe"]) * 100 for r in both
                                            if r["eta_s"] and r["eta_fe"]])) if both else None)
    json.dump(dict(summary=out, rows=rows), open(a.model + "_e2e.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("data")
    t.add_argument("--out", required=True)
    t.add_argument("--test", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--hidden", type=int, nargs="+", default=[128, 128, 128])
    t.add_argument("--var", type=float, default=0.9995)
    t.add_argument("--lhs-test-only", action="store_true")
    t.add_argument("--n-train", type=int, default=0, help="subsample the training split (learning curve)")
    e = sp.add_parser("e2e")
    e.add_argument("data")
    e.add_argument("model")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--max", type=int, default=300)
    a = ap.parse_args()
    cmd_train(a) if a.cmd == "train" else cmd_e2e(a)


if __name__ == "__main__":
    main()
