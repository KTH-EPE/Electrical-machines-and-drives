# -*- coding: utf-8 -*-
"""
Latent-space topology search (D5.5 proof of concept).

Decision vector: VAE latent z (box of the encoded training set) + stator w_t, d_s. One evaluation:
  decode z -> rotor image -> topo.legalise (block magnets, end voids, free barriers, UCL rules) -> real geometry:
  centrifugal stress FE at 24 360 rpm (topo.core.section_pk, em=False) -> re-encode the legal image -> VAE heads
  (meshed-MEC physics + FE residual): psi_d, psi_q, T maps and iron-loss coefficients -> sizing (IPOPT, k_fe 1.7:
  shortest L meeting 0-100 km/h, base speed, J, KPI 12 > 95 %) -> WLTC Cl.3 loss [Wh/km].
Objectives: L [mm], magnet mass [kg], WLTC loss [Wh/km]; constraints: rules, stress, sizing requirements (demag is
checked in the FE verification). NSGA-II (opt.nsga2 operators) on a multiprocessing pool.

    python -m topo.search run results/topo_search1 --model results/vae_topo/model.pt --data results/topo_v1/dataset.npz \
        --pop 256 --gen 30 --workers 256
    python -m topo.search verify results/topo_search1 --k 8 --workers 8      # full FE chain on the front
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from os.path import join, dirname, abspath, isfile

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))

G = {}                                     # per-worker state
PSI_RES = os.environ.get("PSI_RES", "0") == "1"
FILLET = float(os.environ.get("FILLET", "1.0"))          # mm, round the legalised pockets (topo.fillet; 0 = off)
TORQUE_CONT = os.environ.get("TORQUE_CONT", "1") == "1"  # torque violation without the +1 offset of opt.evaluate


def _init(model_path, box):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from mec.vae import load_model
    torch, model, ck = load_model(model_path)
    torch.set_num_threads(1)
    G.update(torch=torch, model=model, ck=ck, lo=np.array(box[0]), hi=np.array(box[1]))


def _decode(v):
    torch, model = G["torch"], G["model"]
    z = G["lo"] + np.asarray(v[:-2]) * (G["hi"] - G["lo"])
    with torch.no_grad():
        im = model.decode(torch.from_numpy(z[None].astype(np.float32))).numpy()[0]
    w_t = 3.0 + v[-2] * 1.9
    d_s = 10.0 * v[-1]
    return im, w_t, d_s, np.array([2 * v[-2] - 1, 2 * v[-1] - 1], np.float32)


def demag_placeholder(sec):
    """sizing needs sec['demag']; the search does not judge demagnetisation (FE verification does): margins 2"""
    Id = np.array(sec["Id"])
    pd0 = np.array(sec["psi_d"])[0]                          # Iq = 0 row, over Id
    I = [150.0, 300.0, 450.0, 600.0]
    pdn = [float(np.interp(-i, Id, pd0)) for i in I]
    return dict(I=I, negId=[[2.0, 0.0]] * 4, mtpa=[[2.0, 0.0]] * 4, psi_d_negId=pdn, psi_m150=float(pd0[-1]) * 0.92)


def evaluate_v(v, keep=True):
    from topo.legalise import legalise
    from topo.core import section_pk, image, evaluate, to_json, C
    t0 = time.time()
    im, w_t, d_s, cond = _decode(v)
    pk, info = legalise(im)
    rec = dict(v=list(map(float, v)), w_t=w_t, d_s=d_s)
    if pk is None or not info.get("ok"):
        viol = (info or {}).get("viol", {"magnets": 1.0})
        rec.update(f=[1e3, 1e2, 1e2], cv=100.0 + sum(max(0.0, x) for x in viol.values()), stage="legalise")
        return rec
    if FILLET > 0:
        from topo.fillet import fillet_pockets
        pk, _ = fillet_pockets(pk, FILLET)
    rec["pockets"] = to_json(pk)
    rec["legal"] = {k: info[k] for k in ("magnets", "end_voids", "barriers")}
    return stress_em_size(pk, w_t, d_s, cond, rec, t0)


def demag_fe(pk, w_t, d_s, sec):
    """FE demagnetisation check of opt.evaluate.em_maps (150 C, n_pos rotor positions, -Id and MTPA at 4 currents) on
    the real geometry; the MTPA angle comes from the surrogate torque map. 9 FE points (~15 s) instead of the 82 of a
    full section. search v3 (2026-12-11): with the placeholder all 8 front designs failed demag in the FE check."""
    from scipy.interpolate import RectBivariateSpline
    from opt.evaluate import _fe, stator_props, C
    G, _ = stator_props(w_t, d_s)
    _, fe, dq = _fe(pk, G)
    kBr = 1 + C["alpha_Br"] * (C["T_demag"] - C["T_perf"])
    Hk = C["k_sq"] * C["Hcj20"] * (1 + C["beta_Hcj"] * (C["T_demag"] - 20.0))
    sT = RectBivariateSpline(np.array(sec["Iq"]), np.array(sec["Id"]), np.array(sec["T"]))
    dem = dict(I=list(C["demag_I"]), negId=[], mtpa=[], psi_d_negId=[])
    gam = np.radians(np.linspace(90, 160, 71))
    for I in C["demag_I"]:
        r, _ = dq.point(-I, 0.0, scale=kBr, demag=True, demag_hk=Hk)
        dem["negId"].append([Hk / max(-r["Hmin"], 1.0), r["frac_demag"]])
        dem["psi_d_negId"].append(r["psi_d"])
        gm = gam[int(np.argmax([float(sT(I * np.sin(g), I * np.cos(g))[0, 0]) for g in gam]))]
        r, _ = dq.point(I * np.cos(gm), I * np.sin(gm), scale=kBr, demag=True, demag_hk=Hk)
        dem["mtpa"].append([Hk / max(-r["Hmin"], 1.0), r["frac_demag"]])
    r0, _ = dq.point(0.0, 0.0, scale=kBr)
    dem["psi_m150"] = r0["psi_d"]
    fe.pm_scale = 1.0
    return dem


DEMAG_MODE = os.environ.get("DEMAG", "0")                     # 0 placeholder, 1 FE, head (VAE demag head), hybrid
DEMAG = DEMAG_MODE == "1"
DEMAG_BAND = (0.85, 1.2)                                         # hybrid: FE when the head's margin falls in this band                   # FE demag in the loop (topo.search_p sets it)
EMFE = os.environ.get("EMFE", "0") == "1"                     # B test: full FE EM maps + demag instead of the VAE


def stress_em_size(pk, w_t, d_s, cond, rec, t0):
    """legal pockets -> centrifugal stress FE -> VAE physics heads on the rotor image -> sizing (shared by topo.search_p)"""
    from topo.core import section_pk, image, evaluate, C
    sec = section_pk(pk, w_t, d_s, em=False)
    rec["sigma"] = sec.get("sigma_ucl_MPa")
    cv_s = max(0.0, sec["sigma_ucl_MPa"] * 1e6 / C["sigma_lim"] - 1)
    if cv_s > 0.15:                                          # far over the stress limit: no EM evaluation
        rec.update(f=[1e3, 1e2, 1e2], cv=10.0 + 10 * cv_s, stage="stress")
        return rec
    if EMFE:                                                 # equal-budget reference: no surrogate at all
        from topo.core import em_maps, stator_props
        sec.update(em_maps(pk, stator_props(w_t, d_s)[0]))
        rec["T_map_max"] = float(np.max(sec["T"]))
        return _size(sec, rec, t0)
    from mec.vae import predict
    # flux maps from the meshed-MEC head only: with few FE-labelled rotors passing the stress gate the FE residual head
    # over-fits (test error 15 % vs 4 % for the MEC head); the iron-loss head keeps its FE correction (3 %)
    p = predict(G["torch"], G["model"], G["ck"], image(pk, R_i=38e-3)[None], cond[None], psi_res=PSI_RES)
    rec["T_map_max"] = float(np.max(p["T"][0]))
    I = np.linspace(-630, 0, 8)
    sec.update(Id=I.tolist(), Iq=np.linspace(0, 630, 8).tolist(), psi_d=p["psi_d"][0].tolist(),
               psi_q=p["psi_q"][0].tolist(), T=p["T"][0].tolist(), core_Id=list(C["core_Id"]),
               core_Iq=list(C["core_Iq"]), core_abc=p["core_abc"][0].tolist())
    use_fe = DEMAG
    if DEMAG_MODE in ("head", "hybrid") and "demag" in p:
        sec["demag"] = p["demag"][0]
        rec["demag_src"] = "head"
        if DEMAG_MODE == "hybrid":
            mg = np.r_[np.array(sec["demag"]["negId"])[:, 0], np.array(sec["demag"]["mtpa"])[:, 0]]
            use_fe = bool(np.any((mg > DEMAG_BAND[0]) & (mg < DEMAG_BAND[1])))
    if use_fe:
        try:
            sec["demag"] = demag_fe(pk, w_t, d_s, sec)
            rec["demag_src"] = "fe"
            rec["demag_fe"] = sec["demag"]                 # kept as a label for the VAE demag head
        except Exception:
            rec.update(f=[1e3, 1e2, 1e2], cv=50.0, stage="demag", err=traceback.format_exc()[-300:])
            return rec
    elif "demag" not in sec:
        sec["demag"] = demag_placeholder(sec)
    return _size(sec, rec, t0)


def _size(sec, rec, t0):
    from topo.core import evaluate
    try:
        ev = evaluate(sec)
    except Exception:
        rec.update(f=[1e3, 1e2, 1e2], cv=50.0, stage="sizing", err=traceback.format_exc()[-300:])
        return rec
    f = ev["f"] if len(ev["f"]) == 3 else ev["f"] + [1e2]
    info_ = ev.get("info") or {}
    vt = (info_.get("viol") or {}).get("torque", 0.0)
    if TORQUE_CONT and vt >= 1.0:              # opt.evaluate: torque = 1 + excess -> the population sat at cv ~ 1
        ev["cv"] = float(ev["cv"]) - 1.0       # (diag3 B); keep the excess only, continuous across the boundary
    rec.update(f=[float(x) for x in f], cv=float(ev["cv"]), stage="ok", t=time.time() - t0,
               info={k: info_.get(k) for k in ("L", "m_mag", "Nt", "a", "I_lim", "n_b", "T_max", "t_acc", "J_rated",
                                                "eta_kpi", "viol", "wltc")})
    return rec


def latent_box(model_path, data_path, q=(0.5, 99.5)):
    from mec.vae import load_model, load_data
    torch, model, ck = load_model(model_path)
    D = load_data(data_path)
    with torch.no_grad():
        mu = np.concatenate([model.encode(torch.from_numpy(D["img"][i:i + 512]))[0].numpy()
                             for i in range(0, len(D["img"]), 512)])
    return np.percentile(mu, q[0], 0), np.percentile(mu, q[1], 0), mu, D


def warm_latents(model_path, patterns, n_max=64, seed=0):
    """latent seeds from feasible designs of earlier searches (gen_*.json with cv == 0 and pockets): pockets -> rotor
    image (R_i 38 mm) -> encoder mean; cond from (w_t, d_s). Spread over the first objective (stack length)."""
    import glob
    from topo.core import image, from_json
    from mec.vae import load_model
    recs = []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            recs += [r for r in json.load(open(f))["recs"] if r.get("cv") == 0 and "pockets" in r]
    if not recs:
        return np.zeros((0, 0)), np.zeros((0, 2))
    seen, uniq = set(), []
    for r in sorted(recs, key=lambda r: r["f"][0]):
        k = (round(r["f"][0], 2), round(r["f"][1], 4))
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    sel = [uniq[int(round(i))] for i in np.linspace(0, len(uniq) - 1, min(n_max, len(uniq)))]
    torch, model, ck = load_model(model_path)
    img = np.array([image(from_json(r["pockets"]), R_i=38e-3) for r in sel], np.float32)
    with torch.no_grad():
        mu = model.encode(torch.from_numpy(img))[0].numpy()
    cond = np.array([[(r["w_t"] - 3.0) / 1.9, r["d_s"] / 10.0] for r in sel])
    print(f"warm start: {len(sel)} seeds from {len(uniq)} feasible designs ({len(recs)} records)", flush=True)
    return mu, np.clip(cond, 0, 1)


def run(folder, model_path, data_path, pop=256, gen=30, workers=8, seed=1, n_seed=64, warm=None):
    import opt.nsga2 as ng
    os.makedirs(folder, exist_ok=True)
    lo, hi, mu, D = latent_box(model_path, data_path)
    nz = len(lo)
    ng.LO, ng.HI = np.zeros(nz + 2), np.ones(nz + 2)             # operators work on the unit box
    rng = np.random.default_rng(seed)
    # initial population: encoded dataset designs (best FE-gated first if available) + random latent points
    idx = rng.permutation(len(mu))[:n_seed]
    if "gates" in D:
        g = np.asarray(D["gates"], float)
        good = np.where(np.nan_to_num(g[:, 1], nan=1e9) == 0)[0]
        if len(good):
            idx = np.r_[rng.permutation(good)[:n_seed // 2], idx][:n_seed]
    Xs = np.clip((mu[idx] - lo) / (hi - lo), 0, 1)
    cs = np.clip((np.asarray(D["cond"])[idx] + 1) / 2, 0, 1)
    X0 = np.c_[Xs, cs]
    if warm:
        mw, cw = warm_latents(model_path, warm, n_max=n_seed)
        if len(mw):
            X0 = np.r_[np.c_[np.clip((mw - lo) / (hi - lo), 0, 1), cw], X0][:max(n_seed, len(mw)) + n_seed // 2]
    X = np.r_[X0, rng.random((pop - len(X0), nz + 2))]
    json.dump(dict(lo=lo.tolist(), hi=hi.tolist(), model=model_path, data=data_path), open(join(folder, "box.json"), "w"))
    with Pool(workers, initializer=_init, initargs=(model_path, (lo.tolist(), hi.tolist()))) as P:
        R = P.map(evaluate_v, list(X), chunksize=1)
        for gi in range(gen + 1):
            F = np.array([r["f"] for r in R])
            CV = np.array([r["cv"] for r in R])
            json.dump(dict(gen=gi, recs=R), open(join(folder, f"gen_{gi:03d}.json"), "w"), default=float)
            feas = CV == 0
            print(f"gen {gi}: feasible {feas.sum()}/{len(R)}  stages {dict(zip(*np.unique([r['stage'] for r in R], return_counts=True)))}"
                  + (f"  best L {F[feas, 0].min():.1f} mm, m {F[feas, 1].min():.3f} kg, WLTC {F[feas, 2].min():.2f} Wh/km" if feas.any() else ""),
                  flush=True)
            if gi == gen:
                break
            rank, cd = ng.rank_crowd(F, CV)
            par = ng.tournament(rng, rank, cd, pop)
            kids = []
            for a, b in zip(par[0::2], par[1::2]):
                c1, c2 = ng.sbx(rng, X[a], X[b])
                kids += [ng.mutate(rng, c1), ng.mutate(rng, c2)]
            K = np.array(kids[:pop])
            RK = P.map(evaluate_v, list(K), chunksize=1)
            XA, RA = np.r_[X, K], R + RK
            FA = np.array([r["f"] for r in RA])
            CA = np.array([r["cv"] for r in RA])
            rank, cd = ng.rank_crowd(FA, CA)
            order = np.lexsort((-cd, rank))[:pop]
            X, R = XA[order], [RA[i] for i in order]
    print("done")


def _verify_one(args):
    rec, folder = args
    from topo.core import section_pk, evaluate, from_json
    try:
        sec = section_pk(from_json(rec["pockets"]), rec["w_t"], rec["d_s"])
        ev = evaluate(sec) if "psi_d" in sec else dict(cv=None)
        return dict(search=rec, sec=sec, ev=ev)
    except Exception:
        return dict(search=rec, err=traceback.format_exc()[-500:])


def verify(folder, k=8, workers=8):
    import glob
    import opt.nsga2 as ng
    last = sorted(glob.glob(join(folder, "gen_*.json")))[-1]
    R = [r for r in json.load(open(last))["recs"] if r["cv"] == 0 and "pockets" in r]
    if not R:
        print("no feasible designs")
        return
    F = np.array([r["f"] for r in R])
    rank, cd = ng.rank_crowd(F, np.zeros(len(F)))
    front = [R[i] for i in np.where(rank == 0)[0]]
    front.sort(key=lambda r: r["f"][0])
    sel = [front[int(round(i))] for i in np.linspace(0, len(front) - 1, min(k, len(front)))]
    seen, uniq = set(), []
    for r in sel:
        key = tuple(np.round(r["v"], 6))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    with Pool(workers) as P:
        out = P.map(_verify_one, [(r, folder) for r in uniq])
    json.dump(out, open(join(folder, "verify.json"), "w"), default=float)
    for o in out:
        s, ev = o["search"], o.get("ev") or {}
        info = ev.get("info") or {}
        print(f"VAE: L {s['f'][0]:.1f} m {s['f'][1]:.3f} WLTC {s['f'][2]:.2f} | FE: f {ev.get('f')} cv {ev.get('cv')} "
              f"sigma {o.get('sec', {}).get('sigma_ucl_MPa')} eta_kpi {info.get('eta_kpi')} demag {info.get('demag', {}).get('frac')}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("folder")
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--pop", type=int, default=256)
    r.add_argument("--gen", type=int, default=30)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--warm", nargs="*", default=None, help="gen_*.json globs: feasible designs encoded as latent seeds")
    v = sub.add_parser("verify")
    v.add_argument("folder")
    v.add_argument("--k", type=int, default=8)
    v.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.folder, a.model, a.data, a.pop, a.gen, a.workers, a.seed, warm=a.warm)
    else:
        verify(a.folder, a.k, a.workers)
