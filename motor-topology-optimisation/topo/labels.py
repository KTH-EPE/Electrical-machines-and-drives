# -*- coding: utf-8 -*-
"""
Labels for the topology dataset (results/topo_v1/designs/*.json from topo.families):

  mec      meshed-MEC maps (psi_d, psi_q, T on the FE 8 x 8 grid, psi_m) of every design      -> mec/<key>.json
  fe       in-house FE chain of a random subset (topo.core: stress, maps, core loss, demag, sizing with IPOPT and
           k_fe 1.7, WLTC Cl.3)                                                                 -> fe/<key>.json
  collect  dataset.npz for mec.vae (images, MEC maps, FE maps where available, X = [w_t, d_s], family, gates)

    python -m topo.labels mec results/topo_v1 --workers 256
    python -m topo.labels fe results/topo_v1 --per-family 100 --workers 256
    python -m topo.labels collect results/topo_v1
Finished designs are skipped (resubmit to continue).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import traceback
from os.path import join, dirname, abspath, isfile, basename, splitext

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from topo.core import from_json, holes_m          # noqa: E402

FAMS = None


def _fresh(dst, src):
    """label exists and is newer than its design file (a re-sampled design with the same key must be relabelled)"""
    return isfile(dst) and os.path.getmtime(dst) >= os.path.getmtime(src)


def _mec_one(args):
    f, outdir, npos = args
    key = splitext(basename(f))[0]
    dst = join(outdir, "mec", key + ".json")
    if _fresh(dst, f):
        return key, "done"
    try:
        from mec.opt_bridge import mec_maps
        D = json.load(open(f))
        pk = from_json(D["pockets"])
        m = mec_maps(None, npos=npos, holes=holes_m(pk), tooth=(D["w_t"] * 1e-3, D["d_s"] * 1e-3))
        json.dump(dict(key=key, family=D["family"], mec=m), open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        return key, "ok"
    except Exception:
        json.dump(dict(key=key, error=traceback.format_exc()), open(join(outdir, "err", key + ".mec.json"), "w"))
        return key, "error"


def _loss_one(args):
    f, outdir, n6 = args
    key = splitext(basename(f))[0]
    dst = join(outdir, "mec_loss", key + ".json")
    if _fresh(dst, f):
        return key, "done"
    try:
        from mec.opt_bridge import JsonPMSM, V0_JSON
        from mec.mec_loss import core_grid
        from opt.evaluate import C
        D = json.load(open(f))
        M = JsonPMSM(V0_JSON, nth=144, hr=0.5e-3, hs=0.5e-3, sub=4, holes=holes_m(from_json(D["pockets"])),
                     tooth=(D["w_t"] * 1e-3, D["d_s"] * 1e-3))
        M.calibrate(verbose=False)
        t0 = time.time()
        CA = core_grid(M, C["core_Id"], C["core_Iq"], n6=n6)
        json.dump(dict(key=key, core_Id=list(C["core_Id"]), core_Iq=list(C["core_Iq"]), core_abc=CA.tolist(), n6=n6,
                       t=time.time() - t0), open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        return key, "ok"
    except Exception:
        json.dump(dict(key=key, error=traceback.format_exc()), open(join(outdir, "err", key + ".loss.json"), "w"))
        return key, "error"


def _fe_one(args):
    f, outdir = args
    key = splitext(basename(f))[0]
    dst = join(outdir, "fe", key + ".json")
    if _fresh(dst, f):
        return key, "done"
    try:
        from topo.core import section_pk, evaluate
        D = json.load(open(f))
        sec = section_pk(from_json(D["pockets"]), D["w_t"], D["d_s"])
        ev = evaluate(sec) if sec.get("ok_geom") and "psi_d" in sec else dict(cv=None)
        json.dump(dict(key=key, family=D["family"], sec=sec, ev=ev), open(dst + ".tmp", "w"), default=float)
        os.replace(dst + ".tmp", dst)
        return key, "ok"
    except Exception:
        json.dump(dict(key=key, error=traceback.format_exc()), open(join(outdir, "err", key + ".fe.json"), "w"))
        return key, "error"


def run(mode, outdir, workers=1, npos=3, per_family=None, seed=0, keys=None, n6=6):
    from multiprocessing import Pool
    for d in ("mec", "mec_loss", "fe", "err"):
        os.makedirs(join(outdir, d), exist_ok=True)
    files = sorted(glob.glob(join(outdir, "designs", "*.json")))
    if keys:
        files = [f for f in files if splitext(basename(f))[0] in set(keys)]
    if mode in ("fe", "mecloss") and per_family:
        rng = np.random.default_rng(seed)
        by = {}
        for f in files:
            by.setdefault(basename(f).split("_")[0], []).append(f)
        files = [g for v in by.values() for g in rng.permutation(v)[:per_family]]
    jobs = [(f, outdir, npos) for f in files] if mode == "mec" else \
        [(f, outdir, n6) for f in files] if mode == "mecloss" else [(f, outdir) for f in files]
    fn = dict(mec=_mec_one, mecloss=_loss_one, fe=_fe_one)[mode]
    print(f"{mode}: {len(jobs)} designs, {workers} workers", flush=True)
    t0, n, st = time.time(), 0, {}
    with Pool(workers) as P:
        for key, s in P.imap_unordered(fn, jobs, chunksize=1):
            n += 1
            st[s] = st.get(s, 0) + 1
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f} s {st}", flush=True)


def collect(outdir, out=None):
    keys, fam, X, IMG, EP, EQ, ET, PM, FP, FQ, FT, has_fe, gate, MC, FC = ([] for _ in range(15))
    DN, DM, DP, D0, HD = ([] for _ in range(5))                 # FE demag labels (topo.add_demag layout)
    zc = np.full((3, 3, 3), np.nan)
    z = np.full((8, 8), np.nan)
    for f in sorted(glob.glob(join(outdir, "mec", "*.json"))):
        R = json.load(open(f))
        k = R["key"]
        dd = join(outdir, "designs", k + ".json")
        if not _fresh(f, dd):
            continue                                     # stale MEC label (design re-sampled after labelling)
        D = json.load(open(dd))
        keys.append(k); fam.append(R["family"])
        X.append([D["w_t"], D["d_s"]])
        IMG.append(np.load(join(outdir, "img", k + ".npz"))["img"])
        e = R["mec"]
        EP.append(e["psi_d"]); EQ.append(e["psi_q"]); ET.append(e["T"]); PM.append(e["psi_m"])
        g = dict()
        ff = join(outdir, "fe", k + ".json")
        ok = False
        if _fresh(ff, dd):
            F = json.load(open(ff))
            s = F["sec"]
            ok = "psi_d" in s
            ev = F.get("ev") or {}
            info = ev.get("info") or {}
            g = dict(sigma=s.get("sigma_ucl_MPa", np.nan), cv=ev.get("cv"), L=(ev.get("f") or [np.nan])[0],
                     m_mag=info.get("m_mag", np.nan), eta_kpi=info.get("eta_kpi", np.nan),
                     wltc=(info.get("wltc") or {}).get("Wh_km", np.nan))
        lf = join(outdir, "mec_loss", k + ".json")
        MC.append(json.load(open(lf))["core_abc"] if _fresh(lf, dd) else zc)
        FC.append(s["core_abc"] if ok and "core_abc" in s else zc)
        has_fe.append(ok)
        dm = s.get("demag") if ok else None
        okd = bool(dm) and len(dm.get("negId", [])) == 4
        DN.append(dm["negId"] if okd else np.full((4, 2), np.nan)); DM.append(dm["mtpa"] if okd else np.full((4, 2), np.nan))
        DP.append(dm["psi_d_negId"] if okd else np.full(4, np.nan)); D0.append(dm["psi_m150"] if okd else np.nan)
        HD.append(okd)
        FP.append(s["psi_d"] if ok else z); FQ.append(s["psi_q"] if ok else z); FT.append(s["T"] if ok else z)
        gate.append([g.get(q, np.nan) if g.get(q) is not None else np.nan for q in ("sigma", "cv", "L", "m_mag", "eta_kpi", "wltc")])
    out = out or join(outdir, "dataset")
    GRID = 630.0
    np.savez_compressed(out + ".npz", keys=np.array(keys), family=np.array(fam), X=np.array(X, float),
                        images=np.array(IMG), mec_psi_d=np.array(EP), mec_psi_q=np.array(EQ), mec_T=np.array(ET),
                        mec_psi_m=np.array(PM), fe_psi_d=np.array(FP), fe_psi_q=np.array(FQ), fe_T=np.array(FT),
                        has_fe=np.array(has_fe), gates=np.array(gate, float),
                        mec_core=np.array(MC, float), fe_core=np.array(FC, float),
                        gate_names=np.array(["sigma_MPa", "cv", "L_mm", "m_mag_kg", "eta_kpi", "wltc_Wh_km"]),
                        dem_negId=np.array(DN, float), dem_mtpa=np.array(DM, float), dem_psi_d_negId=np.array(DP, float),
                        dem_psi_m150=np.array(D0, float), has_dem=np.array(HD, bool), demag_I=np.array([150.0, 300.0, 450.0, 600.0]),
                        Id=np.linspace(-GRID, 0, 8), Iq=np.linspace(0, GRID, 8))
    print(f"{len(keys)} designs, {int(np.sum(has_fe))} with FE -> {out}.npz")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mec", "mecloss", "fe", "collect"])
    ap.add_argument("--n6", type=int, default=6, help="rotor positions over 60 deg el for the MEC iron loss")
    ap.add_argument("outdir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--npos", type=int, default=3)
    ap.add_argument("--per-family", type=int, default=None)
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    if a.mode == "collect":
        collect(a.outdir)
    else:
        run(a.mode, a.outdir, a.workers, a.npos, a.per_family, keys=a.keys, n6=a.n6)
