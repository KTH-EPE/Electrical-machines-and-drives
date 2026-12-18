"""Per-family accuracy of the open-circuit lumped models against FE (open circuit, V0 stator):
  FE (in-house, opt.evaluate._fe), meshed MEC psi_m (JsonPMSM.calibrate, nth 144), old lumped MEC (mec.lumped,
  tier-1 graph + calibrate) and HMEC (mec.hmec, Song/Jo/Kim 2021 generalised), N designs per family from
  results/topo_v1 (designs tar) and results/topo_v2 (designs/*.json).
Run from IPMSM/:
    python -m mec.hmec_family_scan --data results/topo_v1 results/topo_v2 --per-family 5 --workers 32 --out topo/out/hmec_fam
"""
import argparse, glob, json, os, sys, tarfile, time, traceback
from os.path import join, basename, splitext
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def collect(folder, per):
    seen, out = {}, []
    files = sorted(glob.glob(join(folder, "designs", "*.json")))
    if files:
        it = ((splitext(basename(f))[0], json.load(open(f))) for f in files)
    else:
        def it_tar():
            for t in glob.glob(join(folder, "designs*.tar*")) + glob.glob(join(folder, "*.tar*")):
                with tarfile.open(t) as T:
                    for m in T:
                        if m.name.endswith(".json") and "designs" in m.name:
                            D = json.load(T.extractfile(m))
                            if "pockets" in D:
                                yield splitext(basename(m.name))[0], D
                return
        it = it_tar()
    for key, D in it:
        fam = D.get("family", key.rsplit("_", 2)[0])
        if seen.get(fam, 0) >= per:
            continue
        seen[fam] = seen.get(fam, 0) + 1
        out.append((f"{basename(folder)}:{key}", fam, D))
    return out


def one(arg):
    name, fam, D = arg
    from mec.hmec_compare import fe_ref, hmec_run, _topo_holes, V0_JSON
    from opt.evaluate import C
    row = dict(design=name, family=fam)
    try:
        pk, holes, (w_t, d_s) = _topo_holes(D)
        tooth = ((w_t or C["w_t0"]) * 1e-3, (d_s or 0.0) * 1e-3)
        f = fe_ref(pk, w_t=w_t, d_s=d_s or 0.0)
        row.update(psi_m_fe=f["psi_m"] * 1e3, cog_pp_fe=float(np.ptp(f["T_cog"])), t_fe=f["t"])
        h, _ = hmec_run(holes, f["slot0"], f["alpha0"], f["alpha_psi"], f["alpha_cog"], f["theta"])
        row.update(psi_m_hmec=h["psi_m"] * 1e3, cog_pp_hmec=float(np.ptp(h["T_cog"])), t_hmec=h["t"],
                   hmec_n_magnets=h["circuit"].get("n_magnets"))
    except Exception as e:                                        # noqa: BLE001
        row["err_fe_hmec"] = repr(e)[:300]
    try:
        from mec.pmsm_json import JsonPMSM
        from mec.lumped import rotor_graph, stator_graph, LumpedMEC
        t0 = time.time()
        M = JsonPMSM(V0_JSON, 144, 0.5e-3, 0.5e-3, 4, holes=holes, tooth=tooth)
        row["psi_m_mec"] = float(M.calibrate(verbose=False)) * 1e3
        row["t_mec"] = time.time() - t0
        t0 = time.time()
        G = rotor_graph(M); stator_graph(G, M); L = LumpedMEC(G, M)
        row["psi_m_lumped"] = float(L.calibrate()) * 1e3
        row["t_lumped"] = time.time() - t0
    except Exception as e:                                        # noqa: BLE001
        row["err_mec_lumped"] = repr(e)[:300]
    return row


def report(rows, out):
    import collections
    lines = []
    fams = collections.OrderedDict()
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    def err(r, k):
        fe = r.get("psi_m_fe")
        v = r.get(f"psi_m_{k}")
        if fe is None or v is None or fe < 5:            # skip near-zero-flux designs (relative error meaningless)
            return np.nan
        return 100 * (v / fe - 1)
    lines.append("psi_m error vs FE [%], median |err| (median signed) per family; designs with FE psi_m < 5 mWb excluded")
    lines.append(f"{'family':10s} {'n':>3s} {'FE mWb':>7s} | {'meshed MEC':>16s} | {'old lumped':>16s} | {'HMEC':>16s} | fail lumped/HMEC")
    allm = {k: [] for k in ("mec", "lumped", "hmec")}
    for fam, R in fams.items():
        s = []
        for k in ("mec", "lumped", "hmec"):
            e = np.array([err(r, k) for r in R]); e = e[np.isfinite(e)]
            allm[k] += list(e)
            s.append(f"{np.median(np.abs(e)):6.1f} ({np.median(e):+6.1f})" if len(e) else f"{'-':>16s}")
        fl = sum(1 for r in R if not r.get("psi_m_lumped")) ; fh = sum(1 for r in R if not r.get("psi_m_hmec"))
        fe = np.median([r.get("psi_m_fe", np.nan) for r in R])
        lines.append(f"{fam:10s} {len(R):3d} {fe:7.1f} | {s[0]:>16s} | {s[1]:>16s} | {s[2]:>16s} | {fl}/{fh}")
    s = [f"{np.median(np.abs(allm[k])):6.1f} / {np.max(np.abs(allm[k])):6.1f}" if allm[k] else "-" for k in allm]
    lines.append(f"{'ALL':10s} median|err| / max|err|: meshed {s[0]}, lumped {s[1]}, HMEC {s[2]}")
    t = {k: np.median([r[f't_{k}'] for r in rows if f't_{k}' in r]) for k in ("fe", "mec", "lumped", "hmec")}
    lines.append("median time per design [s]: " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))
    open(join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--per-family", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="topo/out/hmec_fam")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for d in a.data:
        J = collect(d, a.per_family)
        print(d, len(J), "designs", flush=True)
        jobs += J
    rows = []
    from multiprocessing import Pool
    with Pool(a.workers) as P:
        for r in P.imap_unordered(one, jobs):
            rows.append(r)
            print(json.dumps(r, default=float), flush=True)
            json.dump(rows, open(join(a.out, "rows.json"), "w"), indent=1, default=float)
    report(rows, a.out)


if __name__ == "__main__":
    main()
