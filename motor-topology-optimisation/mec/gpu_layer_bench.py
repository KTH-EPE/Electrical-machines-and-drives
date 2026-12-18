# -*- coding: utf-8 -*-
"""
VAE and meshed MEC on ONE GPU: decode latents on the device -> MEC layer (mec.mec_layer_gpu, one device batch per
stator) -> torque -> gradient back to the latents, all in one autograd graph.

  1. timing vs batch size B (designs per call; items = B x ops x positions), split decode / cells / solve / adjoint
  2. correctness: GPU layer vs the CPU numpy MECLayer on the same decoded images (psi and image gradient)
  3. latent refinement PoC (option B): a few normalised gradient steps on z maximising the MEC torque at the
     highest-current operating point, weights frozen; MEC torque before / after

    python -m mec.gpu_layer_bench results/vae_topo_v2/model.pt results/topo_v2/dataset.npz --out results/gpu_layer
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

P = 4                                                    # pole pairs (V0)


def torque(torch, psi, ops):
    i = torch.tensor(ops, dtype=psi.dtype, device=psi.device)                 # [n_ops, 2] (Id, Iq)
    return 1.5 * P * (psi[..., 0] * i[:, 1] - psi[..., 1] * i[:, 0])           # [B, n_ops]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("--out", default="results/gpu_layer")
    ap.add_argument("--B", default="1,4,16,64,128")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--npos", type=int, default=2)
    ap.add_argument("--n-ref", type=int, default=4)
    ap.add_argument("--raw", action="store_true", help="raw decoded images, no warm start (previous behaviour)")
    ap.add_argument("--refine", type=int, default=16, help="designs in the refinement PoC (0 = skip)")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--dz", type=float, default=0.15, help="latent step length per design and step")
    a = ap.parse_args()
    from mec.vae import load_model, load_data
    from mec.mec_layer import MECLayer, mec_psi
    from mec.mec_layer_gpu import MECLayerGPU, clean_image, clean_image_np
    os.makedirs(a.out, exist_ok=True)
    torch, model, ck = load_model(a.model)
    dev = torch.device(a.device)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    D = load_data(a.data)
    Bs = [int(x) for x in a.B.split(",")]
    idx = np.random.default_rng(0).permutation(len(D["img"]))[:max(Bs + [a.refine, a.n_ref])]
    with torch.no_grad():
        mu = model.encode(torch.from_numpy(D["img"][idx]).to(dev))[0]
    ops = [(-150.0, 150.0), (-250.0, 250.0)]
    layer = MECLayerGPU(ops=ops, npos=a.npos, R_i=38e-3, backend="torch", device=a.device, warm=not a.raw)
    prj = (lambda t: t) if a.raw else (lambda t: clean_image(torch, t))
    prj_np = (lambda t: t) if a.raw else clean_image_np
    rep = dict(device=str(torch.cuda.get_device_name(0)) if dev.type == "cuda" else "cpu", ops=ops, npos=a.npos,
               model=a.model, timing=[])
    with torch.no_grad():
        layer.forward(prj_np(model.decode(mu[:1]).double().cpu().numpy()))      # stator set-up (cached), not timed
    # 1. timing
    for B in Bs:
        z = mu[:B].clone().requires_grad_(True)
        sync()
        t0 = time.time()
        x = prj(model.decode(z).double())
        sync()
        t_dec = time.time() - t0
        psi = mec_psi(torch, layer, x)
        T = torque(torch, psi, ops)
        T.sum().backward()
        sync()
        t_all = time.time() - t0
        r = dict(B=B, items=B * len(ops) * a.npos, t_total=t_all, t_per_design=t_all / B, t_decode=t_dec,
                 **{f"t_{k}": v for k, v in layer.timing.items()}, **layer.stats(),
                 grad_norm=float(z.grad.norm()), T_median=float(T[:, -1].median()))
        rep["timing"].append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    # 2. correctness vs the CPU numpy layer
    with torch.no_grad():
        x = prj_np(model.decode(mu[:a.n_ref]).double().cpu().numpy())
    ref = MECLayer(ops=ops, npos=a.npos, R_i=38e-3)
    t0 = time.time()
    p_ref = ref.forward(x)
    g = np.random.default_rng(1).normal(size=p_ref.shape)
    g_ref = ref.backward(g)
    t_cpu = time.time() - t0
    layer.last = {}
    p_gpu = layer.forward(x)
    g_gpu = layer.backward(g)
    rep["check"] = dict(n=a.n_ref, psi_max_abs_diff=float(np.abs(p_ref - p_gpu).max()),
                        grad_rel_diff=float(np.abs(g_ref - g_gpu).max() / max(np.abs(g_ref).max(), 1e-30)),
                        t_cpu_forward_backward_per_design=t_cpu / a.n_ref,
                        res_max_cpu=max(s_[4] for s_ in ref.saved), **{f"gpu_{k}": v for k, v in layer.stats().items()})
    print("check", rep["check"], flush=True)
    # 3. latent refinement PoC (weights frozen, normalised steps per design)
    if a.refine:
        z = mu[:a.refine].clone()
        traj = []
        for s in range(a.steps + 1):
            z.requires_grad_(True)
            x = prj(model.decode(z).double())
            psi = mec_psi(torch, layer, x)
            T = torque(torch, psi, ops)[:, -1]
            traj.append(T.detach().cpu().numpy().tolist())
            st = layer.stats()
            print(f"refine step {s}: MEC T median {float(T.median()):.1f} Nm  min {float(T.min()):.1f}  "
                  f"res_max {st['res_max']:.1e}  newton_max {st['newton_max']}", flush=True)
            if s == a.steps:
                break
            (-T.sum()).backward()
            with torch.no_grad():
                gz = z.grad
                z = z - a.dz * gz / gz.norm(dim=1, keepdim=True).clamp_min(1e-12)
        T0, T1 = np.array(traj[0]), np.array(traj[-1])
        rep["refine"] = dict(n=a.refine, steps=a.steps, dz=a.dz, T_start=T0.tolist(), T_end=T1.tolist(),
                             gain_pct_median=float(np.median((T1 / np.maximum(T0, 1e-3) - 1) * 100)),
                             improved=int((T1 > T0).sum()))
        with torch.no_grad():
            x0 = model.decode(mu[:a.refine]).cpu().numpy()
            x1 = model.decode(z).cpu().numpy()
        np.savez_compressed(os.path.join(a.out, "refine_images.npz"), x0=x0, x1=x1, T=np.array(traj))
        print("refine", {k: v for k, v in rep["refine"].items() if not k.startswith("T_")}, flush=True)
    json.dump(rep, open(os.path.join(a.out, "bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
