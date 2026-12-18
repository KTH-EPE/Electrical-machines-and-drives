# -*- coding: utf-8 -*-
"""Why does the latent search find no feasible rotor?  (2026-12-10)

A  v2A / v2B (known feasible with FE) through every map source the search could use: FE, meshed MEC, VAE MEC head.
   If v2B is infeasible on the MEC / VAE path, the search pipeline is biased, not the design space.
B  the best search candidates: full violation set at L_max and at longer stacks (what fails besides torque?).
C  dataset designs (MEC maps + MEC iron loss, FE stress): is any of the 12 000 feasible on the MEC path?

    python -W ignore -m topo.diag3 [--n-per-family 40] [--workers 64]
"""
from __future__ import annotations

import glob
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from os.path import join, dirname, abspath

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")              # 64 workers x multithreaded BLAS stalled part C (diag3, diag3b)
import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))

DATA = os.environ.get("DIAG_DATA", "results/topo_v1")
MODEL = os.environ.get("DIAG_MODEL", "results/vae_topo/model.pt")
LS = (122.0, 150.0, 200.0)


def with_maps(sec, Id, Iq, pd, pq, T, core_abc, demag=None):
    from opt.evaluate import C
    from topo.search import demag_placeholder
    s = dict(sec)
    s.update(Id=list(map(float, Id)), Iq=list(map(float, Iq)), psi_d=np.asarray(pd).tolist(),
             psi_q=np.asarray(pq).tolist(), T=np.asarray(T).tolist(), core_Id=list(C["core_Id"]),
             core_Iq=list(C["core_Iq"]), core_abc=np.asarray(core_abc).tolist())
    s["demag"] = demag if demag is not None else demag_placeholder(s)
    return s


def sizing_report(sec, Ls=LS):
    """compact sizing diagnosis: grid T max, MTPA reach, objectives, per-length violations"""
    from opt.evaluate import Sizing, objectives, C
    out = dict(sigma=sec.get("sigma_ucl_MPa"), T_grid_max=float(np.max(sec["T"])))
    try:
        sz = Sizing(sec)
        out["mtpa_rows"] = int(len(sz.mtpa))
        out["mtpa_T_max"] = float(sz.mtpa[-1, 0]) if len(sz.mtpa) else None
        f, cv, info = objectives(sec)
        out.update(f=[round(float(v), 3) for v in f], cv=round(float(cv), 4),
                   viol={k: round(float(v), 3) for k, v in (info.get("viol") or {}).items()})
        per = {}
        for L in Ls:
            o = sz.at_length(L)
            per[L] = dict(T_req_ref=round(float(o["T_req"]) / (L / C["L0"]), 1),
                          viol={k: round(float(v), 3) for k, v in o["viol"].items() if v > 0})
        out["at_L"] = per
    except Exception as e:                                          # noqa: BLE001
        out["err"] = repr(e)[:300]
    return out


# ---------------------------------------------------------------------------- A
def part_a():
    from opt import rotor_param as rp
    from opt.evaluate import C
    from topo.core import section_pk, image, holes_m
    from mec.opt_bridge import mec_maps
    from mec.vae import load_model, predict
    torch, model, ck = load_model(MODEL)
    for name in ("v2A", "v2B"):
        x = json.load(open(f"opt/designs/KTH_IPMSM_{name}.json"))
        x = x.get("x", x)
        q = {k: v for k, v in x.items() if k not in ("w_t", "d_s")}
        pk = rp.pockets(rp.build(q))
        w_t, d_s = x.get("w_t", C["w_t0"]), x.get("d_s", 0.0)
        t0 = time.time()
        fe = section_pk(pk, w_t, d_s)                                # FE maps, FE core, FE demag
        base = section_pk(pk, w_t, d_s, em=False)
        m = mec_maps(None, npos=3, holes=holes_m(pk), tooth=(w_t * 1e-3, d_s * 1e-3))
        cond = np.array([[(w_t - 3.0) / 1.9 * 2 - 1, d_s / 10.0 * 2 - 1]], np.float32)
        p = predict(torch, model, ck, image(pk, R_i=38e-3)[None], cond, psi_res=False)
        src = dict(
            FE=fe,
            FE_placeholder_demag=with_maps(base, fe["Id"], fe["Iq"], fe["psi_d"], fe["psi_q"], fe["T"], fe["core_abc"]),
            MEC_feCore=with_maps(base, m["Id"], m["Iq"], m["psi_d"], m["psi_q"], m["T"], fe["core_abc"]),
            VAE=with_maps(base, m["Id"], m["Iq"], p["psi_d"][0], p["psi_q"][0], p["T"][0], p["core_abc"][0]),
        )
        print(f"== A {name}: sigma {fe.get('sigma_ucl_MPa'):.1f} MPa, magnet {fe['magnet_area_mm2']:.1f} mm2  "
              f"T_grid_max FE {np.max(fe['T']):.1f}  MEC {np.max(m['T']):.1f}  VAE {np.max(p['T'][0]):.1f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        for k, s in src.items():
            print(f"  {k:22s}", json.dumps(sizing_report(s)), flush=True)


# ---------------------------------------------------------------------------- B
def part_b(run=None, k=8):
    from topo.core import section_pk, image, from_json
    from mec.vae import load_model, predict
    runs = sorted(glob.glob("results/topo_search*"))
    run = run or runs[-1]
    last = sorted(glob.glob(join(run, "gen_*.json")))[-1]
    R = [r for r in json.load(open(last))["recs"] if r.get("stage") == "ok"]
    R.sort(key=lambda r: r["cv"])
    torch, model, ck = load_model(MODEL)
    print(f"== B {last}: {len(R)} candidates at stage ok", flush=True)
    seen = set()
    for r in R:
        key = round(r["f"][1], 3), round(r.get("sigma") or 0, 1)
        if key in seen:
            continue
        seen.add(key)
        pk = from_json(r["pockets"])
        base = section_pk(pk, r["w_t"], r["d_s"], em=False)
        v = r["v"]
        cond = np.array([[2 * v[-2] - 1, 2 * v[-1] - 1]], np.float32)
        p = predict(torch, model, ck, image(pk, R_i=38e-3)[None], cond, psi_res=False)
        s = with_maps(base, np.linspace(-630, 0, 8), np.linspace(0, 630, 8), p["psi_d"][0], p["psi_q"][0], p["T"][0],
                      p["core_abc"][0])
        print(f"  m_area {base['magnet_area_mm2']:.0f} mm2 legal {r.get('legal')}", json.dumps(sizing_report(s)), flush=True)
        if len(seen) >= k:
            break


# ---------------------------------------------------------------------------- C
_D = {}


def _c_one(i):
    from topo.core import section_pk, from_json
    if not _D:
        Z = np.load(join(DATA, "dataset.npz"))
        _D.update({k: Z[k] for k in ("keys", "family", "Id", "Iq", "mec_psi_d", "mec_psi_q", "mec_T", "mec_core")})
    D = _D
    key = str(D["keys"][i])
    J = json.load(open(join(DATA, "designs", key + ".json")))
    base = section_pk(from_json(J["pockets"]), J["w_t"], J["d_s"], em=False)
    if not base.get("ok_geom"):
        return dict(i=i, key=key, family=str(D["family"][i]), geom=base["geom_viol"])
    s = with_maps(base, D["Id"], D["Iq"], D["mec_psi_d"][i], D["mec_psi_q"][i], D["mec_T"][i], D["mec_core"][i])
    r = sizing_report(s, Ls=(122.0, 200.0))
    r.update(i=i, key=key, family=str(D["family"][i]))
    return r


def part_c(n_per_family=40, workers=64):
    D = np.load(join(DATA, "dataset.npz"))
    fam = D["family"]
    Tm = D["mec_T"].reshape(len(fam), -1).max(1)
    ok_core = np.isfinite(D["mec_core"].reshape(len(fam), -1)).all(1)
    rng = np.random.default_rng(0)
    idx = []
    for f in np.unique(fam):
        s = np.where((fam == f) & ok_core)[0]
        top = s[np.argsort(-Tm[s])][: n_per_family // 2]                      # strongest by MEC torque
        rnd = rng.permutation(np.setdiff1d(s, top))[: n_per_family - len(top)]  # and a random sample
        idx += list(top) + list(rnd)
    print(f"== C dataset (MEC maps + MEC core + FE stress): {len(idx)} designs", flush=True)
    t0 = time.time()
    out = []
    with Pool(workers) as P:
        for r in P.imap_unordered(_c_one, idx, chunksize=1):
            out.append(r)
            if len(out) % 16 == 0:
                print(f"  C {len(out)}/{len(idx)}  {time.time() - t0:.0f} s", flush=True)
                json.dump(out, open("topo/out/diag3_C.json", "w"), default=float)
    json.dump(out, open("topo/out/diag3_C.json", "w"), default=float)
    from opt.evaluate import C
    lim = C["sigma_lim"] / 1e6
    for f in np.unique(fam):
        o = [r for r in out if r["family"] == f]
        g = [r for r in o if "sigma" in r]
        sig = np.array([r["sigma"] for r in g], float)
        feas = [r for r in g if r.get("cv") == 0]
        feas_sizing = [r for r in g if r.get("cv") is not None and r["cv"] - 10 * max(0.0, r["sigma"] / lim - 1) < 1e-9]
        V = Counter(k for r in g for k, v in (r.get("viol") or {}).items() if v > 0)
        print(f"  {f:9s} n {len(o):3d} geom-ok {len(g):3d} sigma<=lim {np.sum(sig <= lim):3d} "
              f"sizing-ok(ignoring stress) {len(feas_sizing):3d} feasible {len(feas):3d}  sigma p10/50 "
              f"{np.nanpercentile(sig, 10) if len(sig) else np.nan:.0f}/{np.nanmedian(sig) if len(sig) else np.nan:.0f}"
              f"  violated {dict(V)}", flush=True)
    best = sorted([r for r in out if r.get("cv") is not None], key=lambda r: r["cv"])[:6]
    for r in best:
        print("  best", r["family"], r["key"], json.dumps({k: r.get(k) for k in ("sigma", "T_grid_max", "mtpa_T_max", "f",
                                                                                  "cv", "viol", "at_L")}), flush=True)


# ---------------------------------------------------------------------------- E
def _e_one(i):
    from topo.core import section_pk, from_json
    key = str(_E["keys"][i])
    J = json.load(open(join(DATA, "designs", key + ".json")))
    t0 = time.time()
    b = section_pk(from_json(J["pockets"]), J["w_t"], J["d_s"], em=False)
    return dict(i=int(i), key=key, ok_geom=bool(b.get("ok_geom")), sigma=b.get("sigma_ucl_MPa"),
                m_area=b.get("magnet_area_mm2"), t=time.time() - t0)


_E = {}


def part_e(n=768, workers=64):
    """FE stress only, stratified by MEC torque: do strong dataset rotors pass 305 MPa at 24 360 rpm?"""
    from opt.evaluate import C
    Z = np.load(join(DATA, "dataset.npz"))
    fam, keys = Z["family"], Z["keys"]
    _E["keys"] = keys
    Tm = Z["mec_T"].reshape(len(fam), -1).max(1)
    bins = (0, 200, 300, 380, 1e9)
    rng = np.random.default_rng(2)
    idx = []
    for f in np.unique(fam):
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = np.where((fam == f) & (Tm >= lo) & (Tm < hi))[0]
            idx += list(rng.permutation(s)[: n // (len(np.unique(fam)) * (len(bins) - 1))])
    print(f"== E FE stress over {len(idx)} dataset designs (stratified by MEC T_max)", flush=True)
    t0 = time.time()
    out = []
    with Pool(workers) as P:
        for r in P.imap_unordered(_e_one, idx, chunksize=1):
            r["family"], r["T_max"] = str(fam[r["i"]]), float(Tm[r["i"]])
            out.append(r)
            if len(out) % 64 == 0:
                print(f"  E {len(out)}/{len(idx)}  {time.time() - t0:.0f} s  (median {np.median([o['t'] for o in out]):.1f} s/design)",
                      flush=True)
    json.dump(out, open("topo/out/diag3_E.json", "w"), default=float)
    lim = C["sigma_lim"] / 1e6
    for f in list(np.unique(fam)) + ["all"]:
        for lo, hi in zip(bins[:-1], bins[1:]):
            o = [r for r in out if (f == "all" or r["family"] == f) and lo <= r["T_max"] < hi]
            g = [r for r in o if r["ok_geom"] and r["sigma"] is not None]
            sig = np.array([r["sigma"] for r in g], float)
            if len(o):
                print(f"  {f:9s} T [{lo:.0f},{hi:.0f}) n {len(o):3d} geom-ok {len(g):3d} sigma<={lim:.0f} {np.sum(sig <= lim):3d}"
                      f"  sigma p10/p50 {np.percentile(sig, 10) if len(sig) else np.nan:.0f}/{np.median(sig) if len(sig) else np.nan:.0f}",
                      flush=True)
    ok = sorted([r for r in out if r["ok_geom"] and r["sigma"] is not None and r["sigma"] <= lim], key=lambda r: -r["T_max"])
    print("  strongest stress-ok:", [(r["family"], r["key"], round(r["T_max"]), round(r["sigma"])) for r in ok[:10]], flush=True)


# ---------------------------------------------------------------------------- D
def part_d(n=3000):
    """VAE MEC head vs meshed MEC over the dataset: is the head biased low on strong rotors?"""
    from mec.vae import load_model, predict, load_data
    torch, model, ck = load_model(MODEL)
    D = load_data(join(DATA, "dataset.npz"))
    fam = np.load(join(DATA, "dataset.npz"))["family"]
    N = len(D["img"])
    idx = np.random.default_rng(1).permutation(N)[:n]
    Tv = []
    for b in range(0, len(idx), 256):
        j = idx[b:b + 256]
        Tv.append(predict(torch, model, ck, D["img"][j], D["cond"][j], psi_res=False)["T"].reshape(len(j), -1).max(1))
    Tv = np.concatenate(Tv)
    Tm = D["mec_T"][idx].max(1)
    print(f"== D VAE head vs meshed MEC, T_grid_max over {len(idx)} dataset designs", flush=True)
    allT = D["mec_T"].max(1)
    for f in np.unique(fam):
        a = allT[fam == f]
        m = fam[idx] == f
        r = Tv[m] / Tm[m]
        print(f"  {f:9s} N {len(a):5d} MEC T_max p50/p90/max {np.median(a):.0f}/{np.percentile(a, 90):.0f}/{a.max():.0f}"
              f"   VAE/MEC p10/p50/p90 {np.percentile(r, 10):.3f}/{np.median(r):.3f}/{np.percentile(r, 90):.3f}", flush=True)
    for lo, hi in ((0, 200), (200, 250), (250, 300), (300, 350), (350, 1e9)):
        m = (Tm >= lo) & (Tm < hi)
        if m.sum():
            r = Tv[m] / Tm[m]
            print(f"  MEC T_max in [{lo:.0f},{hi:.0f}): n {m.sum():4d}  VAE/MEC p10/p50/p90 "
                  f"{np.percentile(r, 10):.3f}/{np.median(r):.3f}/{np.percentile(r, 90):.3f}", flush=True)
    print(f"  dataset designs with MEC T_max >= 380 Nm (v2A/v2B level): {(allT >= 380).sum()} of {N}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--n-per-family", type=int, default=40)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    if "E" in a.parts:
        part_e(workers=a.workers)
    if "D" in a.parts:
        part_d()
    if "A" in a.parts:
        part_a()
    if "B" in a.parts:
        part_b()
    if "C" in a.parts:
        part_c(a.n_per_family, a.workers)
