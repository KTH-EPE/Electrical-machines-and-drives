# -*- coding: utf-8 -*-
"""
Physics-informed VAE prototype (D5.5, stage 1 of the KTH framework; PyTorch, CPU is enough for 64 x 64 images).

Data: dataset.npz from mec/opt_bridge.py collect: images [N, 3, 64, 64] (iron fraction f, Br_x, Br_y of half a rotor
pole), MEC maps psi_d, psi_q, T [N, 8, 8] on (Iq, Id) (all designs), FE maps where available (has_fe).

Model (conditional: the rotor is the image, the stator enters as parameters w_t, d_s next to z)
  encoder  conv -> mu, log var (latent z, --zdim)
  decoder  z -> image (f by sigmoid, Br by tanh x 1.2 T)
  physics head  W'(id, iq; z): co-energy MLP; psi_d = dW'/did, psi_q = dW'/diq by autograd (reciprocity built in),
                T = 3/2 p (psi_d iq - psi_q id). Trained on the MEC maps of every design.
  residual head dW'(id, iq; z) for FE - MEC, trained only on designs with FE maps (--n-fe limits their number: learning
                curve "FE labels needed with the MEC").
  --mode direct: no MEC, one co-energy head trained on FE maps only (the baseline of the learning curve).
Loss = recon + beta KL + w_phys (psi, T vs MEC) + w_fe (psi, T vs FE through MEC + residual).

  python -m mec.vae train results/mec_v1/dataset.npz --out results/vae_v1 [--epochs 200 --zdim 16 --n-fe 1000]
  python -m mec.vae train ... --mode direct --n-fe 1000 --out results/vae_direct_1000
  python -m mec.vae smoke        # random data, 2 epochs: checks the installation in a minute
  python -m mec.vae curve results/vae_curve_v1   # learning-curve table + figure from the runs of run_vae_curve_arrhenius.sh
Outputs: <out>/model.pt, metrics.json (test split: recon, psi / T errors vs MEC and FE), recon.png, parity_T.png,
latent.png (2-D PCA of z coloured by T at the MTPA-like corner)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

P_POLE = 4
# stator parameters of the opt designs (opt.nsga2.NAMES: ... 'w_t', 'd_s' are the last two of 19), bounds of opt_run2
STATOR_COLS = (17, 18)
STATOR_LO = np.array([3.0, 0.0], np.float32)
STATOR_HI = np.array([4.9, 10.0], np.float32)
I_SCALE, PSI_SCALE = 630.0, 0.1
N_DEM = 21                                # demag head: 8 margins, 8 log area fractions, 4 psi_d(-Id), psi_m at 150 C
FRAC_FLOOR = 1e-5          # i_n = i / 630 A, psi_n = psi / 0.1 Wb -> W'_n = W' / 63 J


def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))
    return torch


def build_model(torch, zdim=16, width=32, hidden=128, ncond=2):
    nn = torch.nn

    class CoEnergy(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Linear(zdim + ncond + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

        def forward(s, z, idn, iqn):
            """z [B, zdim + ncond] (latent + stator condition), idn, iqn [B, K] (normalised, requires_grad) -> W'_n [B, K]"""
            B, K = idn.shape
            h = torch.cat([z[:, None, :].expand(B, K, z.shape[1]), idn[..., None], iqn[..., None]], -1)
            return s.net(h)[..., 0]

    class VAE(nn.Module):
        def __init__(s):
            super().__init__()
            c = width
            s.enc = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), nn.SiLU(), nn.Conv2d(c, 2 * c, 4, 2, 1), nn.SiLU(),
                                  nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.SiLU(), nn.Conv2d(4 * c, 4 * c, 4, 2, 1), nn.SiLU(),
                                  nn.Flatten())                                   # 64 -> 4: [4c, 4, 4]
            s.mu, s.lv = nn.Linear(64 * c, zdim), nn.Linear(64 * c, zdim)
            s.dec_in = nn.Linear(zdim, 64 * c)
            s.dec = nn.Sequential(nn.ConvTranspose2d(4 * c, 4 * c, 4, 2, 1), nn.SiLU(),
                                  nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), nn.SiLU(),
                                  nn.ConvTranspose2d(2 * c, c, 4, 2, 1), nn.SiLU(),
                                  nn.ConvTranspose2d(c, 3, 4, 2, 1))
            s.c = c
            s.phys = CoEnergy()                 # MEC co-energy
            s.res = CoEnergy()                  # FE - MEC (or FE alone in --mode direct)
            mlp = lambda: nn.Sequential(nn.Linear(zdim + ncond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                        nn.Linear(hidden, 27))
            s.core = mlp()                      # MEC iron-loss coefficients (log a, b, c on the 3 x 3 grid, standardised)
            s.core_res = mlp()                  # FE - MEC in the same space (or FE alone in --mode direct)
            s.demag = nn.Sequential(nn.Linear(zdim + ncond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                    nn.Linear(hidden, N_DEM))   # FE demag labels (dem_target layout), trained where has_dem

        def encode(s, x):
            h = s.enc(x)
            return s.mu(h), s.lv(h)

        def decode(s, z):
            h = s.dec(s.dec_in(z).view(-1, 4 * s.c, 4, 4))
            return torch.cat([torch.sigmoid(h[:, :1]), 1.2 * torch.tanh(h[:, 1:])], 1)

    return VAE()


def psi_from(torch, head, z, idn, iqn, create_graph=True):
    """co-energy head -> psi_d, psi_q (normalised) by autograd"""
    idn = idn.clone().requires_grad_(True)
    iqn = iqn.clone().requires_grad_(True)
    W = head(z, idn, iqn)
    gd, gq = torch.autograd.grad(W.sum(), (idn, iqn), create_graph=create_graph)
    return gd, gq


def torque(pd, pq, idn, iqn):
    """normalised psi and currents -> T [Nm]"""
    return 1.5 * P_POLE * PSI_SCALE * I_SCALE * (pd * iqn - pq * idn)


def dem_target(neg, mtpa, pdn, pm):
    """FE demag labels -> head targets [N, 21]: margins Hk/|Hmin| (clipped 0...3) for -Id and MTPA at the 4 currents,
    area fractions as (log10(f + 1e-5) + 5) / 5, psi_d under -Id and psi_m at 150 C (/ PSI_SCALE)"""
    lf = lambda f: (np.log10(np.clip(f, 0, 1) + FRAC_FLOOR) + 5) / 5
    return np.concatenate([np.clip(neg[..., 0], 0, 3), np.clip(mtpa[..., 0], 0, 3), lf(neg[..., 1]), lf(mtpa[..., 1]),
                           pdn / PSI_SCALE, pm[:, None] / PSI_SCALE], 1).astype(np.float32)


def dem_from(y, demag_I=(150.0, 300.0, 450.0, 600.0)):
    """head output [B, 21] -> list of sec["demag"] dicts (opt.evaluate layout)"""
    fr = lambda v: np.clip(10 ** (v * 5 - 5) - FRAC_FLOOR, 0, 1)
    out = []
    for r in np.asarray(y, float):
        out.append(dict(I=list(demag_I), negId=np.c_[r[0:4], fr(r[8:12])].tolist(), mtpa=np.c_[r[4:8], fr(r[12:16])].tolist(),
                        psi_d_negId=(r[16:20] * PSI_SCALE).tolist(), psi_m150=float(r[20] * PSI_SCALE)))
    return out


def load_data(path):
    Z = np.load(path)
    # datasets collected before the EMC -> MEC rename carry the keys emc_*
    D = {k: Z[k] for k in Z.files}
    for k in list(D):
        if k.startswith("emc_") and "mec_" + k[4:] not in D:
            D["mec_" + k[4:]] = D[k]
    img = D["images"].astype(np.float32)
    Id, Iq = D["Id"], D["Iq"]
    IQ, ID = np.meshgrid(Iq, Id, indexing="ij")                   # maps are [Iq, Id]
    cur = np.stack([ID.ravel() / I_SCALE, IQ.ravel() / I_SCALE]).astype(np.float32)   # [2, K]
    f = lambda k: (D[k].reshape(len(img), -1) / PSI_SCALE).astype(np.float32)
    X = D["X"].astype(np.float32)
    cond = X[:, list(STATOR_COLS)] if X.shape[1] > max(STATOR_COLS) else \
        X[:, :2] if X.shape[1] == 2 else np.zeros((len(img), 2), np.float32)       # topo datasets: X = [w_t, d_s]
    cond = ((cond - STATOR_LO) / (STATOR_HI - STATOR_LO) * 2 - 1).astype(np.float32)    # [-1, 1] over the opt bounds
    out = dict(img=img, cur=cur, cond=cond, mec_d=f("mec_psi_d"), mec_q=f("mec_psi_q"),
               mec_T=D["mec_T"].reshape(len(img), -1).astype(np.float32),
               fe_d=f("fe_psi_d"), fe_q=f("fe_psi_q"), fe_T=D["fe_T"].reshape(len(img), -1).astype(np.float32),
               has_fe=D["has_fe"].astype(bool), X=D["X"], keys=D["keys"])
    if "mec_core" in D:                                           # iron-loss coefficients [N, 3, 3, 3] (Iq, Id, abc)
        lg = lambda A: np.log(np.clip(np.asarray(A, float).reshape(len(img), -1), 1e-12, None))
        M = lg(D["mec_core"])
        ok = np.isfinite(M).all(1)
        mu, sd = M[ok].mean(0), M[ok].std(0) + 1e-6
        out.update(core_mu=mu.astype(np.float32), core_sd=sd.astype(np.float32),
                   mec_core=np.nan_to_num((M - mu) / sd).astype(np.float32), has_mec_core=ok)
        Fc = lg(D["fe_core"]) if "fe_core" in D else np.full_like(M, np.nan)
        okf = np.isfinite(Fc).all(1) & out["has_fe"]
        out.update(fe_core=np.nan_to_num((Fc - mu) / sd).astype(np.float32), has_fe_core=okf)
    if "has_dem" in D:                                           # FE demag labels (topo.add_demag)
        hd = D["has_dem"].astype(bool) & np.isfinite(D["dem_psi_m150"])
        y = dem_target(np.nan_to_num(D["dem_negId"]), np.nan_to_num(D["dem_mtpa"]), np.nan_to_num(D["dem_psi_d_negId"]),
                       np.nan_to_num(D["dem_psi_m150"]))
        out.update(dem_y=y, has_dem=hd)
    for k in ("family", "gates"):
        if k in D:
            out[k] = D[k]
    return out


def train(data, out, epochs=200, zdim=16, beta=1e-3, w_phys=1.0, w_fe=1.0, n_fe=None, mode="residual", lr=1e-3,
          batch=128, test=0.15, seed=0, w_dem=1.0):
    torch = _torch()
    torch.manual_seed(seed)
    os.makedirs(out, exist_ok=True)
    N = len(data["img"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    nte = int(round(test * N))
    te, tr = perm[:nte], perm[nte:]
    fe_tr = tr[data["has_fe"][tr]]
    if n_fe is not None:
        fe_tr = fe_tr[:n_fe]
    use_fe = np.zeros(N, bool)
    use_fe[fe_tr] = True
    T = lambda a: torch.from_numpy(np.asarray(a))
    img, cur = T(data["img"]), T(data["cur"])
    ed, eq, eT = T(data["mec_d"]), T(data["mec_q"]), T(data["mec_T"])
    fd, fq, fT = T(np.nan_to_num(data["fe_d"])), T(np.nan_to_num(data["fe_q"])), T(np.nan_to_num(data["fe_T"]))
    ufe = T(use_fe)
    has_core = "mec_core" in data
    if has_core:
        ec, fc = T(data["mec_core"]), T(data["fe_core"])
        uec, ufc = T(data["has_mec_core"]), T(data["has_fe_core"] & use_fe)
    model = build_model(torch, zdim, ncond=data["cond"].shape[1])
    cnd = T(data["cond"])
    has_dem = "has_dem" in data and bool(data["has_dem"][tr].any())
    if has_dem:
        dy, udem = T(data["dem_y"]), T(data["has_dem"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Tsc = float(np.nanmax(np.abs(data["mec_T"])))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = torch.from_numpy(rng.permutation(tr))
        tot = {}
        for b in range(0, len(idx), batch):
            j = idx[b:b + batch]
            x = img[j]
            mu, lv = model.encode(x)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            xr = model.decode(z)
            zc = torch.cat([z, cnd[j]], 1)            # heads see the rotor latent + the stator parameters
            rec = torch.nn.functional.binary_cross_entropy(xr[:, :1].clamp(1e-5, 1 - 1e-5), x[:, :1]) + \
                torch.nn.functional.mse_loss(xr[:, 1:], x[:, 1:])
            kl = -0.5 * torch.mean(1 + lv - mu ** 2 - lv.exp())
            B = len(j)
            idn, iqn = cur[0].expand(B, -1), cur[1].expand(B, -1)
            loss = rec + beta * kl
            parts = dict(rec=rec.item(), kl=kl.item())
            if mode == "residual":
                pd, pq = psi_from(torch, model.phys, zc, idn, iqn)
                lp = torch.mean((pd - ed[j]) ** 2 + (pq - eq[j]) ** 2) + torch.mean(((torque(pd, pq, idn, iqn) - eT[j]) / Tsc) ** 2)
                loss = loss + w_phys * lp
                parts["phys"] = lp.item()
            if has_core:
                mc = uec[j]
                if mode == "residual" and mc.any():
                    lc = torch.mean((model.core(zc[mc]) - ec[j][mc]) ** 2)
                    loss = loss + w_phys * lc
                    parts["core"] = lc.item()
                mf = ufc[j]
                if mf.any():
                    pc = model.core_res(zc[mf]) + (model.core(zc[mf]) if mode == "residual" else 0)
                    lcf = torch.mean((pc - fc[j][mf]) ** 2)
                    loss = loss + w_fe * lcf
                    parts["core_fe"] = lcf.item()
            if has_dem:
                md = udem[j]
                if md.any():
                    ld = torch.mean((model.demag(zc[md]) - dy[j][md]) ** 2)
                    loss = loss + w_dem * ld
                    parts["dem"] = ld.item()
            m = ufe[j]
            if m.any():
                zf, idf, iqf = zc[m], idn[m], iqn[m]
                rd, rq = psi_from(torch, model.res, zf, idf, iqf)
                if mode == "residual":
                    pd_, pq_ = psi_from(torch, model.phys, zf, idf, iqf)
                    rd, rq = rd + pd_, rq + pq_
                lf = torch.mean((rd - fd[j][m]) ** 2 + (rq - fq[j][m]) ** 2) + \
                    torch.mean(((torque(rd, rq, idf, iqf) - fT[j][m]) / Tsc) ** 2)
                loss = loss + w_fe * lf
                parts["fe"] = lf.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in parts.items():
                tot[k] = tot.get(k, 0.0) + v * B
        sched.step()
        hist.append({k: v / len(tr) for k, v in tot.items()})
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep:4d} " + " ".join(f"{k} {v:.4g}" for k, v in hist[-1].items()) + f"  {time.time() - t0:.0f} s",
                  flush=True)
    torch.save(dict(state=model.state_dict(), zdim=zdim, mode=mode, ncond=int(data["cond"].shape[1]),
                    stator_cols=list(STATOR_COLS), stator_lo=STATOR_LO.tolist(), stator_hi=STATOR_HI.tolist(),
                    core_mu=data.get("core_mu"), core_sd=data.get("core_sd"), Id=data.get("Id_A"), Iq=data.get("Iq_A"),
                    demag=has_dem),
               os.path.join(out, "model.pt"))
    met = evaluate(torch, model, data, te, mode, out)
    if has_dem:
        met.update(dem_metrics(torch, model, data, te), n_dem_train=int(data["has_dem"][tr].sum()))
    met.update(N=N, n_train=len(tr), n_test=len(te), n_fe_train=int(use_fe.sum()), mode=mode, zdim=zdim, epochs=epochs,
               beta=beta, t_train_s=time.time() - t0, history=hist[-1])
    json.dump(met, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in met.items() if k != "history"}, indent=1))
    return met


def evaluate(torch, model, data, te, mode, out):
    model.eval()
    T = lambda a: torch.from_numpy(np.asarray(a))
    x = T(data["img"][te])
    with torch.no_grad():
        mu, lv = model.encode(x)
        xr = model.decode(mu)
    B = len(te)
    cur = T(data["cur"])
    mu = torch.cat([mu, T(data["cond"][te])], 1)
    idn, iqn = cur[0].expand(B, -1), cur[1].expand(B, -1)
    met = dict(recon_f_mae=float((xr[:, 0] - x[:, 0]).abs().mean()), recon_Br_mae=float((xr[:, 1:] - x[:, 1:]).abs().mean()))
    pd = pq = None
    if mode == "residual":
        pd, pq = psi_from(torch, model.phys, mu, idn, iqn, create_graph=False)
        Te = torque(pd, pq, idn, iqn).detach().numpy()
        eT = data["mec_T"][te]
        met["T_vs_mec_mae_Nm"] = float(np.mean(np.abs(Te - eT)))
        met["psi_vs_mec_mae_mWb"] = float(100 * np.mean(np.abs(np.r_[pd.detach().numpy() - data["mec_d"][te],
                                                                         pq.detach().numpy() - data["mec_q"][te]])))
    if "mec_core" in data:
        with torch.no_grad():
            cm = model.core(mu).numpy()
            hc = data["has_fe_core"][te]
            if hc.any():
                cf = model.core_res(mu).numpy() + (cm if mode == "residual" else 0)
                sd, m_ = data["core_sd"], data["core_mu"]
                P = lambda Lz: _p_kpi(np.exp(Lz * sd + m_))
                pf, pt = P(cf[hc]), P(data["fe_core"][te][hc])
                met["Pfe_kpi_vs_fe_rel_pct"] = float(100 * np.mean(np.abs(pf / pt - 1)))
                if mode == "residual":
                    pm = P(data["mec_core"][te][hc])
                    met["Pfe_kpi_mec_alone_vs_fe_rel_pct"] = float(100 * np.mean(np.abs(pm / pt - 1)))
                    met["Pfe_kpi_mec_spearman"] = float(_spearman(pm, pt))
    hf = data["has_fe"][te]
    if hf.any():
        rd, rq = psi_from(torch, model.res, mu, idn, iqn, create_graph=False)
        if mode == "residual":
            rd, rq = rd + pd, rq + pq
        Tf = torque(rd, rq, idn, iqn).detach().numpy()[hf]
        fT = data["fe_T"][te][hf]
        met["T_vs_fe_mae_Nm"] = float(np.mean(np.abs(Tf - fT)))
        big = np.abs(fT) > 50
        met["T_vs_fe_rel_pct_T>50"] = float(100 * np.mean(np.abs(Tf[big] / fT[big] - 1))) if big.any() else None
        if mode == "residual":
            eT = data["mec_T"][te][hf]
            met["T_mec_alone_vs_fe_mae_Nm"] = float(np.mean(np.abs(eT - fT)))
            met["T_mec_alone_vs_fe_rel_pct_T>50"] = float(100 * np.mean(np.abs(eT[big] / fT[big] - 1))) if big.any() else None
        _plots(out, x.numpy(), xr.numpy(), fT, Tf, mu.numpy()[:, :mu.shape[1] - data["cond"].shape[1]],
               data["mec_T"][te] if mode == "residual" else None)
    return met


def dem_metrics(torch, model, data, te):
    """demag head on the test designs with FE demag labels: margin MAE, pass / fail per (design, current) with pass =
    area fraction <= 1e-3 under both -Id and MTPA; the dangerous error is a false pass (predicted pass, FE fail)"""
    hd = data["has_dem"][te]
    if not hd.any():
        return dict(n_dem_test=0)
    t = te[hd]
    T = lambda a: torch.from_numpy(np.asarray(a))
    with torch.no_grad():
        mu, _ = model.encode(T(data["img"][t]))
        y = model.demag(torch.cat([mu, T(data["cond"][t])], 1)).numpy()
    yt = data["dem_y"][t]
    fr = lambda v: 10 ** (v * 5 - 5) - FRAC_FLOOR
    ok_t = (fr(yt[:, 8:12]) <= 1e-3) & (fr(yt[:, 12:16]) <= 1e-3)
    ok_p = (fr(y[:, 8:12]) <= 1e-3) & (fr(y[:, 12:16]) <= 1e-3)
    mt = np.minimum(yt[:, 0:4], yt[:, 4:8])
    near = (mt > 0.8) & (mt < 1.25)
    met = dict(n_dem_test=int(hd.sum()), dem_margin_mae=float(np.mean(np.abs(y[:, :8] - yt[:, :8]))),
               dem_pass_share_fe=float(ok_t.mean()), dem_acc=float((ok_t == ok_p).mean()),
               dem_false_pass=float((ok_p & ~ok_t).mean()), dem_false_fail=float((~ok_p & ok_t).mean()),
               dem_acc_near=float((ok_t == ok_p)[near].mean()) if near.any() else None, dem_n_near=int(near.sum()),
               dem_psi_m150_mae_mWb=float(1000 * PSI_SCALE * np.mean(np.abs(y[:, 20] - yt[:, 20]))))
    for i, I in enumerate((150, 300, 450, 600)):
        met[f"dem_acc_{I}A"] = float((ok_t[:, i] == ok_p[:, i]).mean())
    return met


def _p_kpi(C):
    """raw iron loss [W] at the KPI frequency (10 753 rpm, 4 pole pairs), mean over the 3 x 3 core grid"""
    f = 10753.0 / 60 * 4
    C = C.reshape(len(C), 9, 3)
    return (C[:, :, 0] * f + C[:, :, 1] * f ** 2 + C[:, :, 2] * f ** 1.5).mean(1)


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def load_model(path):
    torch = _torch()
    ck = torch.load(path, weights_only=False)
    model = build_model(torch, ck["zdim"], ncond=ck["ncond"])
    model.load_state_dict(ck["state"], strict="demag" in ck)      # older checkpoints have no demag head
    model.eval()
    return torch, model, ck


def predict(torch, model, ck, img, cond, psi_res=True):
    """images [B, 3, 64, 64], cond [B, 2] (normalised) -> latent mu and FE-level maps (psi_d, psi_q [Wb], T [Nm] on the
    8 x 8 grid [Iq, Id]) and iron-loss coefficients [B, 3, 3, 3] (raw, W)"""
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32))
    I = np.linspace(-630, 0, 8)
    Q = np.linspace(0, 630, 8)
    IQ, ID = np.meshgrid(Q, I, indexing="ij")
    with torch.no_grad():
        mu, _ = model.encode(T(img))
    zc = torch.cat([mu, T(cond)], 1)
    B = len(img)
    idn = T(np.tile(ID.ravel() / I_SCALE, (B, 1)))
    iqn = T(np.tile(IQ.ravel() / I_SCALE, (B, 1)))
    pd, pq = psi_from(torch, model.phys, zc, idn, iqn, create_graph=False)
    if ck["mode"] == "residual" and psi_res:                  # psi_res=False: meshed-MEC physics head only
        rd, rq = psi_from(torch, model.res, zc, idn, iqn, create_graph=False)
        pd, pq = pd + rd, pq + rq
    Tq = torque(pd, pq, idn, iqn)
    out = dict(mu=mu.numpy(), psi_d=(pd * PSI_SCALE).detach().numpy().reshape(B, 8, 8),
               psi_q=(pq * PSI_SCALE).detach().numpy().reshape(B, 8, 8), T=Tq.detach().numpy().reshape(B, 8, 8))
    if ck.get("core_mu") is not None:
        with torch.no_grad():
            c = model.core_res(zc) + (model.core(zc) if ck["mode"] == "residual" else 0)
        out["core_abc"] = np.exp(c.numpy() * ck["core_sd"] + ck["core_mu"]).reshape(B, 3, 3, 3)
    if ck.get("demag"):
        with torch.no_grad():
            out["demag"] = dem_from(model.demag(zc).numpy())
    return out


def _plots(out, x, xr, fT, Tf, z, eT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 6, figsize=(15, 5))
    for k in range(6):
        ax[0, k].imshow(x[k, 0], origin="lower", vmin=0, vmax=1); ax[0, k].set_title("image f")
        ax[1, k].imshow(xr[k, 0], origin="lower", vmin=0, vmax=1); ax[1, k].set_title("decoded f")
        for a in ax[:, k]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(out, "recon.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fT.ravel(), Tf.ravel(), ".", ms=2, alpha=.5)
    m = np.nanmax(np.abs(fT))
    ax.plot([-m, m], [-m, m], "k-", lw=.8)
    ax.set_xlabel("T FE [Nm]"); ax.set_ylabel("T VAE head [Nm]"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "parity_T.png"), dpi=110); plt.close(fig)
    zc = z - z.mean(0)
    u, s, vt = np.linalg.svd(zc, full_matrices=False)
    p = zc @ vt[:2].T
    fig, ax = plt.subplots(figsize=(5, 4.5))
    c = eT[:, -1] if eT is not None else None
    sc = ax.scatter(p[:, 0], p[:, 1], c=c, s=5)
    if c is not None:
        fig.colorbar(sc, label="T at the last map point [Nm]")
    ax.set_title("latent space (PCA of z)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "latent.png"), dpi=110); plt.close(fig)


def smoke():
    rng = np.random.default_rng(0)
    N = 64
    img = rng.random((N, 3, 64, 64)).astype(np.float32)
    img[:, 1:] -= 0.5
    Id = np.linspace(-630, 0, 8); Iq = np.linspace(0, 630, 8)
    IQ, ID = np.meshgrid(Iq, Id, indexing="ij")
    pd = (0.1 + 3e-4 * ID)[None] * (1 + 0.1 * rng.random((N, 1, 1)))
    pq = (6e-4 * IQ)[None] * (1 + 0.1 * rng.random((N, 1, 1)))
    T = 1.5 * 4 * (pd * IQ - pq * ID)
    path = "/tmp/vae_smoke.npz"
    np.savez(path, images=img, Id=Id, Iq=Iq, mec_psi_d=pd, mec_psi_q=pq, mec_T=T, fe_psi_d=pd * 1.02, fe_psi_q=pq * 0.98,
             fe_T=T, has_fe=np.arange(N) % 2 == 0, X=np.zeros((N, 2)), keys=np.arange(N).astype(str),
             mec_core=np.exp(rng.normal(size=(N, 3, 3, 3))), fe_core=np.exp(rng.normal(size=(N, 3, 3, 3))))
    train(load_data(path), "/tmp/vae_smoke_out", epochs=2, batch=16)
    torch, model, ck = load_model("/tmp/vae_smoke_out/model.pt")
    p = predict(torch, model, ck, img[:3], np.zeros((3, 2), np.float32))
    assert p["psi_d"].shape == (3, 8, 8) and p["core_abc"].shape == (3, 3, 3, 3)
    print("SMOKE TEST OK")


def curve(root):
    """learning curve: all <root>/*/metrics.json -> curve.json, curve.png (FE-label error of the VAE head vs the number
    of FE-labelled training designs, residual = MEC layer + FE residual, direct = FE only; mean and range over seeds)"""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        m = json.load(open(f))
        rows.append(dict(run=os.path.basename(os.path.dirname(f)), mode=m["mode"], n_fe=m["n_fe_train"], N=m["N"],
                         rel=m.get("T_vs_fe_rel_pct_T>50"), mae=m.get("T_vs_fe_mae_Nm"),
                         mec_rel=m.get("T_mec_alone_vs_fe_rel_pct_T>50"), mec_mae=m.get("T_mec_alone_vs_fe_mae_Nm"),
                         recon_f=m.get("recon_f_mae"), t=m.get("t_train_s")))
    json.dump(rows, open(os.path.join(root, "curve.json"), "w"), indent=1)
    if not any(r["rel"] is not None for r in rows):
        print(f"no finished runs with FE metrics in {root}")
        return
    print(f"{'mode':9s} {'n_fe':>6s} {'runs':>4s} {'T err % (T>50)':>15s} {'MAE Nm':>8s}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for mode, col in (("residual", "C0"), ("direct", "C3")):
        R = [r for r in rows if r["mode"] == mode and r["rel"] is not None]
        ns = sorted({r["n_fe"] for r in R})
        for k, key in enumerate(("rel", "mae")):
            mean = [np.mean([r[key] for r in R if r["n_fe"] == n]) for n in ns]
            lo = [np.min([r[key] for r in R if r["n_fe"] == n]) for n in ns]
            hi = [np.max([r[key] for r in R if r["n_fe"] == n]) for n in ns]
            lab = "MEC layer + FE residual" if mode == "residual" else "FE labels only (no MEC)"
            ax[k].plot(ns, mean, "o-", color=col, label=lab)
            ax[k].fill_between(ns, lo, hi, color=col, alpha=.15)
        for n in ns:
            g = [r for r in R if r["n_fe"] == n]
            print(f"{mode:9s} {n:6d} {len(g):4d} {np.mean([r['rel'] for r in g]):15.2f} {np.mean([r['mae'] for r in g]):8.2f}")
    mec = [r for r in rows if r["mec_rel"] is not None]
    if mec:
        for k, key in enumerate(("mec_rel", "mec_mae")):
            ax[k].axhline(np.mean([r[key] for r in mec]), color="k", ls="--", lw=1, label="meshed MEC alone (no FE)")
        print(f"meshed MEC alone: {np.mean([r['mec_rel'] for r in mec]):.2f} %, {np.mean([r['mec_mae'] for r in mec]):.2f} Nm")
    for a, yl in zip(ax, ("torque error vs FE [%] (|T| > 50 Nm)", "torque MAE vs FE [Nm]")):
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("FE-labelled training designs"); a.set_ylabel(yl)
        a.grid(alpha=.3, which="both")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"VAE learning curve (test split, {rows[0]['N'] if rows else 0} designs)")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "curve.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--zdim", type=int, default=16)
    t.add_argument("--beta", type=float, default=1e-3)
    t.add_argument("--w-phys", type=float, default=1.0)
    t.add_argument("--w-fe", type=float, default=1.0)
    t.add_argument("--n-fe", type=int, default=None)
    t.add_argument("--mode", choices=["residual", "direct"], default="residual")
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--w-dem", type=float, default=1.0)
    sub.add_parser("smoke")
    c = sub.add_parser("curve")
    c.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke()
    elif a.cmd == "curve":
        curve(a.root)
    else:
        train(load_data(a.data), a.out, a.epochs, a.zdim, a.beta, a.w_phys, a.w_fe, a.n_fe, a.mode, batch=a.batch,
              seed=a.seed, w_dem=a.w_dem)


if __name__ == "__main__":
    main()
