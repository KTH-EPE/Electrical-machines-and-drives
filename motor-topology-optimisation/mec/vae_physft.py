# -*- coding: utf-8 -*-
"""
Physics fine-tuning of a trained VAE with the differentiable meshed MEC on decoded designs (D5.6 item 1).

Loss per step = the usual data terms on a batch (reconstruction, KL, co-energy head vs MEC labels)
              + w_cons * L_cons,  L_cons = | psi_head(z) - MEC(decode(z)) |^2  (MEC consistency loss; not an iron loss)  on n_mec latents z = mu + sigma * noise around training designs,
so the decoder learns to produce rotors whose field solution matches what the property head predicts for the same z
(consistency off the data, where the latent search goes). The MEC term back-propagates through the MEC adjoint into the
decoder (mec/mec_layer.py) and into the head.
Stator: each design's (w_t, d_s), rounded to 0.5 / 2.5 mm so that the MEC setups can be cached; the head sees the same
rounded condition.

    python -m mec.vae_physft results/vae_topo_v2/model.pt results/topo_v2/dataset.npz --out results/vae_topo_v2_physft \
        [--steps 150 --n-mec 4 --sigma 0.5 --w-cons 1 --eval 16]
Output: model.pt (same format as mec.vae), metrics.json (consistency before / after on fixed perturbed latents, history).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from mec.vae import load_model, load_data, psi_from, torque, I_SCALE, PSI_SCALE, STATOR_LO, STATOR_HI
from mec.mec_layer import MECLayer, mec_psi

ROUND = np.array([0.5, 2.5])                       # mm grid of the cached stators


def round_cond(c):
    """normalised cond [B, 2] -> rounded normalised cond, tooth (w_t, d_s) [m]"""
    mm = (np.asarray(c, float) + 1) / 2 * (STATOR_HI - STATOR_LO) + STATOR_LO
    mm = np.clip(np.round(mm / ROUND) * ROUND, STATOR_LO, STATOR_HI)
    cn = ((mm - STATOR_LO) / (STATOR_HI - STATOR_LO) * 2 - 1).astype(np.float32)
    return cn, [tuple(v * 1e-3) for v in mm]


def consistency(torch, model, layer, Z, Cn, teeth, idn, iqn):
    """head vs MEC of the decoded designs at the layer's operating points: psi error [mWb], torque error [%]"""
    with torch.no_grad():
        x = model.decode(Z)
    psi_m = layer.forward(x.double().numpy(), teeth)                     # [B, n_ops, 2] Wb
    zc = torch.cat([Z, Cn], 1)
    pd, pq = psi_from(torch, model.phys, zc, idn.expand(len(Z), -1), iqn.expand(len(Z), -1), create_graph=False)
    pd, pq = pd.detach().numpy() * PSI_SCALE, pq.detach().numpy() * PSI_SCALE
    e = np.hypot(pd - psi_m[..., 0], pq - psi_m[..., 1]) * 1e3
    i_d, i_q = idn.numpy()[0] * I_SCALE, iqn.numpy()[0] * I_SCALE
    Th = 1.5 * 4 * (pd * i_q - pq * i_d)
    Tm = 1.5 * 4 * (psi_m[..., 0] * i_q - psi_m[..., 1] * i_d)
    eT = np.abs(Th - Tm) / np.maximum(np.abs(Tm), 1.0) * 100
    return dict(psi_err_mWb_median=float(np.median(e)), psi_err_mWb_p90=float(np.percentile(e, 90)),
                T_err_pct_median=float(np.median(eT)), T_err_pct_p90=float(np.percentile(eT, 90)),
                mec_res_max=float(max(s[4] for s in layer.saved)))


def physft(model_path, data_path, out, steps=150, n_mec=4, sigma=0.5, w_cons=1.0, lr=2e-4, batch=64, beta=1e-3,
           w_phys=1.0, ops=((-150.0, 150.0), (-250.0, 250.0)), npos=2, n_eval=16, seed=0, eval_every=50, R_img=38e-3):
    torch, model, ck = load_model(model_path)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    data = load_data(data_path)
    N = len(data["img"])
    perm = np.random.default_rng(0).permutation(N)                      # same split as mec.vae.train (seed 0, 15 %)
    nte = int(round(0.15 * N))
    te, tr = perm[:nte], perm[nte:]
    T = lambda a: torch.from_numpy(np.asarray(a))
    img, cur, cnd = T(data["img"]), T(data["cur"]), T(data["cond"])
    ed, eq, eT = T(data["mec_d"]), T(data["mec_q"]), T(data["mec_T"])
    Tsc = float(np.nanmax(np.abs(data["mec_T"])))
    layer = MECLayer(ops=ops, npos=npos, R_i=R_img)
    idn = torch.tensor([[o[0] / I_SCALE for o in ops]], dtype=torch.float32)
    iqn = torch.tensor([[o[1] / I_SCALE for o in ops]], dtype=torch.float32)
    # fixed evaluation latents: test designs + sigma noise
    ev = rng.choice(te, n_eval, replace=False)
    with torch.no_grad():
        mu_e, _ = model.encode(img[ev])
    Ze = mu_e + sigma * torch.randn(mu_e.shape, generator=torch.Generator().manual_seed(123))
    Cn_e, teeth_e = round_cond(data["cond"][ev])
    Cn_e = T(Cn_e)
    t0 = time.time()
    model.eval()
    before = consistency(torch, model, layer, Ze, Cn_e, teeth_e, idn, iqn)
    print(f"before: {before}  ({time.time() - t0:.0f} s)", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for it in range(1, steps + 1):
        model.train()
        j = T(rng.choice(tr, batch, replace=False))
        x = img[j]
        mu, lv = model.encode(x)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        xr = model.decode(z)
        zc = torch.cat([z, cnd[j]], 1)
        rec = torch.nn.functional.binary_cross_entropy(xr[:, :1].clamp(1e-5, 1 - 1e-5), x[:, :1]) + \
            torch.nn.functional.mse_loss(xr[:, 1:], x[:, 1:])
        kl = -0.5 * torch.mean(1 + lv - mu ** 2 - lv.exp())
        B = len(j)
        idb, iqb = cur[0].expand(B, -1), cur[1].expand(B, -1)
        pd, pq = psi_from(torch, model.phys, zc, idb, iqb)
        lp = torch.mean((pd - ed[j]) ** 2 + (pq - eq[j]) ** 2) + torch.mean(((torque(pd, pq, idb, iqb) - eT[j]) / Tsc) ** 2)
        # MEC consistency term L_cons on perturbed latents of n_mec training designs
        k = rng.choice(tr, n_mec, replace=False)
        mu_k, _ = model.encode(img[T(k)])
        zk = mu_k + sigma * torch.randn_like(mu_k)
        Cn_k, teeth_k = round_cond(data["cond"][k])
        Cn_k = T(Cn_k)
        xk = model.decode(zk)
        psi_m = mec_psi(torch, layer, xk, teeth_k) / PSI_SCALE                    # [n, n_ops, 2], grad -> decoder
        hd, hq = psi_from(torch, model.phys, torch.cat([zk, Cn_k], 1), idn.expand(n_mec, -1), iqn.expand(n_mec, -1))
        l_cons = torch.mean((hd - psi_m[..., 0]) ** 2 + (hq - psi_m[..., 1]) ** 2)
        loss = rec + beta * kl + w_phys * lp + w_cons * l_cons
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(dict(it=it, rec=rec.item(), phys=lp.item(), cons=l_cons.item(), t=time.time() - t0))
        if it % 10 == 0 or it == 1:
            print(f"step {it:4d} rec {rec.item():.4g} phys {lp.item():.4g} cons {l_cons.item():.4g}  {time.time() - t0:.0f} s",
                  flush=True)
        if it % eval_every == 0 and it < steps:
            model.eval()
            print(f"  eval {it}: {consistency(torch, model, layer, Ze, Cn_e, teeth_e, idn, iqn)}", flush=True)
    model.eval()
    after = consistency(torch, model, layer, Ze, Cn_e, teeth_e, idn, iqn)
    print(f"after: {after}", flush=True)
    ck2 = dict(ck)
    ck2["state"] = model.state_dict()
    ck2["physft"] = dict(steps=steps, n_mec=n_mec, sigma=sigma, w_cons=w_cons, ops=[list(o) for o in ops], npos=npos)
    torch.save(ck2, os.path.join(out, "model.pt"))
    json.dump(dict(before=before, after=after, history=hist, steps=steps, n_mec=n_mec, sigma=sigma, w_cons=w_cons,
                   ops=[list(o) for o in ops], npos=npos, n_eval=n_eval, t_s=time.time() - t0),
              open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--n-mec", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--w-cons", "--w-mec", dest="w_cons", type=float, default=1.0,
                    help="weight of the MEC consistency loss L_cons (--w-mec: old name)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=50)
    a = ap.parse_args()
    physft(a.model, a.data, a.out, a.steps, a.n_mec, a.sigma, a.w_cons, a.lr, n_eval=a.eval, eval_every=a.eval_every)


if __name__ == "__main__":
    main()
