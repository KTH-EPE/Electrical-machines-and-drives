# -*- coding: utf-8 -*-
"""
MEC layer on the GPU, next to the VAE: the designs of one call that share a stator (same grid) are solved as ONE
batch on the device (items = designs x ops x rotor positions), and the adjoint runs on the same batch.

Same interface as mec.mec_layer.MECLayer (forward(img, teeth) -> psi [B, n_ops, 2] numpy, backward(g) -> d/dimg),
so mec_psi(torch, layer, img, teeth) works unchanged. What stays on the CPU: the image -> cell map (sparse, ~ms per
design) and the stator set-up (once per stator, cached). Different stators (w_t, d_s) have different grids (d_s
changes the number of radial rows) -> one device batch per stator group.

    python -m mec.mec_layer_gpu check     (numpy backend: merged batch == per-design MECLayer, forward and gradient)
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from mec.gpu_solver import XP, Solver, Batch, Grid, Steel, linkage
from mec.image_layer import roll_items, unroll_grad
from mec.mec_adjoint import vjp
from mec.mec_layer import MECLayer


def project_br(torch, x, br0=None):
    """make a decoded image physically consistent: |Br| <= Br0 (1 - f) per pixel (magnet only in the non-iron part).
    Legal images are unchanged (magnet pixels f = 0, boundary pixels Br <= Br0 x magnet fraction); decoded images
    carry Br into iron pixels (up to ~0.4 T at f ~ 1), which makes the MEC Newton solve 2-3x slower and leaves some
    items unconverged (adjoint then invalid). Differentiable (torch)."""
    if br0 is None:
        from mec.image_layer import BR0 as br0
    f = x[:, :1].clamp(0.0, 1.0)
    br = x[:, 1:]
    lim = br0 * (1.0 - f)
    mag = torch.sqrt((br ** 2).sum(1, keepdim=True) + 1e-12)
    scale = torch.clamp(lim / mag, max=1.0)
    return torch.cat([x[:, :1], br * scale], 1)


def clean_image(torch, x):
    """decoded image -> clean design image for the MEC: iron binarised at f = 0.5, Br kept only in non-iron pixels.
    Straight-through: the forward pass sees the clean image, the gradient goes to the decoded image unchanged
    (d clean / d x := I). Why: on raw decoded images (grey f, Br bleeding into iron) Newton needs 30-80 iterations and
    some items do not converge (adjoint invalid); on the clean images 15 of 16 test designs converge in 17-22
    iterations from a cold start, like the legal V0 map (17-19). Legal images change only at boundary pixels."""
    f = x[:, :1]
    fb = (f > 0.5).to(x.dtype)
    xc = torch.cat([fb, x[:, 1:] * (1.0 - fb)], 1)
    return x + (xc - x).detach()


def clean_image_np(x):
    fb = (x[:, :1] > 0.5).astype(x.dtype)
    return np.concatenate([fb, x[:, 1:] * (1.0 - fb)], 1)


def project_br_np(x, br0=None):
    if br0 is None:
        from mec.image_layer import BR0 as br0
    f = np.clip(x[:, :1], 0.0, 1.0)
    mag = np.sqrt((x[:, 1:] ** 2).sum(1, keepdims=True) + 1e-12)
    return np.concatenate([x[:, :1], x[:, 1:] * np.minimum(br0 * (1 - f) / mag, 1.0)], 1)


def _sync(xp):
    if xp.t is not None and xp.dev.type == "cuda":
        xp.t.cuda.synchronize()


class MECLayerGPU(MECLayer):
    def __init__(self, *args, backend="torch", device="cuda", warm=True, maxit=40, res_ok=1e-5, **kw):
        super().__init__(*args, **kw)
        self.warm, self.maxit, self.last = warm, maxit, {}          # last solution per (stator, designs)
        self.res_ok = res_ok          # items above this residual after maxit get no gradient (adjoint not valid there)
        self.xp = XP(backend, device)
        self.dev_cache = {}
        self.timing = {}

    def _dev(self, S_):
        """grid, steels and the per-item constants of a stator on the device"""
        k = id(S_)
        if k not in self.dev_cache:
            D, xp = S_.D, self.xp
            G = Grid(xp, {n[2:]: D[n] for n in D if n.startswith("g_")})
            sr = Steel(xp, D["sr_x"], D["sr_c"], *D["sr_lim"])
            ss = Steel(xp, D["ss_x"], D["ss_c"], *D["ss_lim"])
            self.dev_cache[k] = dict(G=G, sr=sr, ss=ss, Wt={})
        return self.dev_cache[k]

    @staticmethod
    def _items(S_, C):
        rr = S_.rows
        full0 = {k: S_.base[k].copy() for k in S_.base}
        for k in ("f", "br_r", "br_t", "nx", "ny", "mu_n"):
            full0[k][rr] = C[k]
        it = [roll_items(full0, S_.shifts[int(S_.D["item_shift"][b])], rr) for b in range(S_.nb)]
        A = lambda k: np.array([i[k] for i in it])
        return dict(f=A("f"), nxn=A("nx"), nyn=A("ny"), mu_n=A("mu_n"), brx=A("br_t"), bry=A("br_r"), jz=S_.jz, st=S_.st)

    def _tick(self, key, t0):
        _sync(self.xp)
        self.timing[key] = self.timing.get(key, 0.0) + time.time() - t0
        return time.time()

    def forward(self, img, teeth=None):
        xp = self.xp
        B = img.shape[0]
        out = np.zeros((B, len(self.ops), 2))
        groups = {}
        for b in range(B):
            S_ = self.stator(None if teeth is None else teeth[b])
            groups.setdefault(id(S_), (S_, []))[1].append(b)
        self.saved, self.timing = [], {}
        for S_, bs in groups.values():
            t = time.time()
            dicts = []
            for j, b in enumerate(bs):
                C = S_.imap.cells(img[b])
                if self.fix_aux is not None:
                    C.update(self.fix_aux[b])
                dicts.append(self._items(S_, C))
            cat = {k: np.concatenate([d[k] for d in dicts]) for k in dicts[0]}
            t = self._tick("cells_cpu", t)
            dv = self._dev(S_)
            n = len(bs)
            if n not in dv["Wt"]:
                dv["Wt"][n] = xp.asarray(np.concatenate([S_.Wt] * n))
            Wt = dv["Wt"][n]
            M = Batch(xp, cat)
            t = self._tick("to_device", t)
            S = Solver(xp, dv["G"], M, dv["sr"], dv["ss"])
            key = (id(S_), n)
            a0 = self.last.get(key) if self.warm else None
            a, res, its = S.solve(a0=None if a0 is None else a0.clone() if hasattr(a0, "clone") else a0.copy(),
                                  tol=self.tol, maxit=self.maxit)
            if self.warm:
                self.last[key] = a
            t = self._tick("solve", t)
            psi = xp.numpy(linkage(dv["G"], a, Wt)).reshape(n, S_.nb, 3)
            for j, b in enumerate(bs):
                cnt = np.zeros(S_.n_ops)
                for i in range(S_.nb):
                    c, s = S_.park[i]
                    o = S_.op_of[i]
                    out[b, o, 0] += c @ psi[j, i]
                    out[b, o, 1] += s @ psi[j, i]
                    cnt[o] += 1
                out[b] /= cnt[:, None]
            self._tick("linkage", t)
            self.saved.append((S_, bs, S, a, Wt, float(np.max(res)), int(np.max(its)), float(np.mean(its)),
                               np.asarray(res) <= self.res_ok))
        return out

    def backward(self, g):
        xp = self.xp
        gi = None
        for S_, bs, S, a, Wt, *rest in self.saved:
            ok = rest[3]
            t = time.time()
            n, nb = len(bs), S_.nb
            ct = np.zeros((n * nb, 3))
            for j, b in enumerate(bs):
                cnt = np.bincount(S_.op_of, minlength=S_.n_ops)
                for i in range(nb):
                    c, s = S_.park[i]
                    o = S_.op_of[i]
                    ct[j * nb + i] = (g[b, o, 0] * c + g[b, o, 1] * s) / cnt[o] * float(ok[j * nb + i])
            gf, gbx, gby, _ = vjp(S, a, xp.asarray(ct), Wt)
            gf, gbx, gby = xp.numpy(gf), xp.numpy(gbx), xp.numpy(gby)
            t = self._tick("adjoint", t)
            rr = S_.rows
            if gi is None:
                gi = np.zeros((g.shape[0], 3, S_.imap.nr_i, S_.imap.nt_i))
            for j, b in enumerate(bs):
                for i in range(nb):
                    k = j * nb + i
                    sh = S_.shifts[int(S_.D["item_shift"][i])]
                    gi[b] += S_.imap.cells_T(unroll_grad(gf[k], sh, rr, False), unroll_grad(gby[k], sh, rr, True),
                                             unroll_grad(gbx[k], sh, rr, True))
            self._tick("cells_T_cpu", t)
        return gi

    def stats(self):
        return dict(res_max=max(s[5] for s in self.saved), newton_max=max(s[6] for s in self.saved),
                    newton_mean=float(np.mean([s[7] for s in self.saved])), groups=len(self.saved),
                    unconverged=int(sum((~s[8]).sum() for s in self.saved)),
                    n_items=int(sum(len(s[8]) for s in self.saved)))


def check(n=3, seed=0, R_i=38e-3):
    """numpy backend: merged batch == per-design MECLayer (forward and image gradient), random smooth images"""
    rng = np.random.default_rng(seed)
    from mec.image_layer import BR0
    imgs = []
    for _ in range(n):
        f = np.ones((64, 64))
        r0, w = rng.integers(10, 40), rng.integers(4, 10)
        f[r0:r0 + w, 8:56] = 0.0                                    # one pocket band
        br = np.zeros((2, 64, 64))
        br[0, r0 + 1:r0 + w - 1, 12:52] = BR0                       # magnet inside, radial-ish
        imgs.append(np.concatenate([f[None], br]))
    img = np.array(imgs)
    ops = ((-150.0, 150.0), (-250.0, 250.0))
    ref = MECLayer(ops=ops, npos=2, R_i=R_i)
    new = MECLayerGPU(ops=ops, npos=2, R_i=R_i, backend="numpy", device="cpu")
    t = time.time()
    p_ref = ref.forward(img)
    t_ref = time.time() - t
    t = time.time()
    p_new = new.forward(img)
    t_new = time.time() - t
    g = rng.normal(size=p_ref.shape)
    g_ref, g_new = ref.backward(g), new.backward(g)
    print(f"psi max |diff| {np.abs(p_ref - p_new).max():.3e} Wb (psi scale {np.abs(p_ref).max():.3f}); "
          f"grad rel diff {np.abs(g_ref - g_new).max() / np.abs(g_ref).max():.3e}; per-design {t_ref:.1f} s, merged {t_new:.1f} s")
    print("timing", {k: round(v, 2) for k, v in new.timing.items()}, new.stats())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    a = ap.parse_args()
    check()
