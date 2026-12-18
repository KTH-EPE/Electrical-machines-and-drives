# -*- coding: utf-8 -*-
"""
Differentiable meshed-MEC layer for the VAE: decoded rotor images -> psi_d, psi_q at a few operating points, with the
exact gradient back to the image (mec/mec_adjoint.py + mec/image_layer.py).

    layer = MECLayer(ops=[(-150, 150), (-250, 250)], npos=2)
    psi = mec_psi(torch, layer, img, teeth)        # img [B, 3, 64, 64] (decoder output), teeth [(w_t, d_s) m] per item
                                                   # psi [B, n_ops, 2] (psi_d, psi_q in Wb), differentiable w.r.t. img

Per design: rotor rows from the image (ImageMap), stator from the V0 JSON with the design's tooth width / slot depth
(JsonPMSM(tooth=...), cached per stator), items = ops x npos rotor positions, one batched Newton solve (numpy backend of
mec/gpu_solver.py, warm start from the previous call of the same design slot), Park transform, mean over positions.
Backward: ct per item from the Park rows, mec_adjoint.vjp, unroll the positions, ImageMap transpose.
Interface normals and mu_n of the cells are held fixed (no gradient), empty cells (f <= 1e-3) have zero sensitivity.

    python -m mec.mec_layer check        (numpy, V0: d psi_d / d pixel vs finite differences through the whole layer)
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np

from mec.gpu_solver import XP, Solver, Batch, linkage, _load
from mec.gpu_batch import prepare, park_rows
from mec.image_layer import ImageMap, roll_items, unroll_grad
from mec.mec_adjoint import vjp


class _Stator:
    """everything that depends only on the stator (tooth) and the operating points: grid, steel, base cells, items"""

    def __init__(self, tooth, ops, npos, nth, json_path, R_i=42e-3):
        from mec.pmsm_json import JsonPMSM
        self.M = JsonPMSM(json_path, nth, 0.5e-3, 0.5e-3, 4, tooth=tooth)
        self.imap = ImageMap(self.M, R_i=R_i)
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "b.npz")
        Id = ",".join(str(float(o[0])) for o in ops)
        Iq = ",".join(str(float(o[1])) for o in ops)
        prepare(json_path, path, nth=nth, hr=0.5e-3, hs=0.5e-3, Id=Id, Iq=Iq, npos=npos, tooth=tooth, verbose=False)
        D = np.load(path, allow_pickle=True)
        # prepare builds the full Id x Iq product: keep the requested pairs only
        keep = [i for i in range(len(D["item_Id"])) if any(abs(D["item_Id"][i] - a) < 1e-9 and abs(D["item_Iq"][i] - b) < 1e-9
                                                            for a, b in ops)]
        self.D = {k: D[k] for k in D.files}
        for k in ("item_Id", "item_Iq", "item_shift", "item_te", "item_Jl"):
            self.D[k] = D[k][keep]
        self.xp = XP("numpy")
        self.G, self.sr, self.ss = _load(D, self.xp)
        self.shifts = self.M.shifts(npos)
        self.rows = self.imap.rows
        self.base = {k: D[f"sh_{n}"][0].copy() for k, n in (("f", "f"), ("nx", "nx"), ("ny", "ny"), ("mu_n", "mun"),
                                                             ("br_t", "brx"), ("br_r", "bry"))}
        nb = len(keep)
        self.nb = nb
        self.Wt = np.broadcast_to(D["Wt"], (nb,) + D["Wt"].shape).copy()
        self.jz = -np.einsum("blz,lzij->bij", self.D["item_Jl"], D["wl"])
        self.st = np.broadcast_to(D["st"], self.jz.shape).copy()
        seq = int(D["seq"])
        self.park = [park_rows(t, seq) for t in self.D["item_te"]]
        self.op_of = np.array([[k for k, (a, b) in enumerate(ops) if abs(self.D["item_Id"][i] - a) < 1e-9 and
                                abs(self.D["item_Iq"][i] - b) < 1e-9][0] for i in range(nb)])
        self.n_ops = len(ops)

    def batch(self, C):
        rr = self.rows
        full0 = {k: self.base[k].copy() for k in self.base}
        for k in ("f", "br_r", "br_t", "nx", "ny", "mu_n"):
            full0[k][rr] = C[k]
        it = [roll_items(full0, self.shifts[int(self.D["item_shift"][b])], rr) for b in range(self.nb)]
        A = lambda k: np.array([i[k] for i in it])
        return Batch(self.xp, dict(f=A("f"), nxn=A("nx"), nyn=A("ny"), mu_n=A("mu_n"), brx=A("br_t"), bry=A("br_r"),
                                   jz=self.jz, st=self.st))


class MECLayer:
    def __init__(self, ops=((-150.0, 150.0), (-250.0, 250.0)), npos=2, nth=144, json_path=None, tol=1e-8, R_i=42e-3):
        """R_i: inner radius of the image rows (opt datasets 42 mm, topo datasets 38 mm: topo.families2.IMG_RI)"""
        self.R_i = R_i
        from mec.opt_bridge import V0_JSON
        self.ops, self.npos, self.nth, self.tol = [tuple(map(float, o)) for o in ops], npos, nth, tol
        self.json = json_path or V0_JSON
        self.cache = {}
        self.saved = None
        self.fix_aux = None              # optional per-design dict(nx, ny, mu_n) to freeze the non-differentiated cell data

    def stator(self, tooth):
        key = None if tooth is None else (round(float(tooth[0]) * 1e4) / 1e4, round(float(tooth[1]) * 1e4) / 1e4)
        if key not in self.cache:
            self.cache[key] = _Stator(None if key is None else (key[0], key[1]), self.ops, self.npos, self.nth, self.json,
                                      R_i=self.R_i)
        return self.cache[key]

    def forward(self, img, teeth=None):
        """img [B, 3, 64, 64] numpy -> psi [B, n_ops, 2]"""
        B = img.shape[0]
        out = np.zeros((B, len(self.ops), 2))
        self.saved = []
        for b in range(B):
            S_ = self.stator(None if teeth is None else teeth[b])
            C = S_.imap.cells(img[b])
            if self.fix_aux is not None:
                C.update(self.fix_aux[b])
            S = Solver(S_.xp, S_.G, S_.batch(C), S_.sr, S_.ss)
            a, res, its = S.solve(tol=self.tol, maxit=60)
            psi = linkage(S_.G, a, S_.Wt)                                    # [nb, 3]
            cnt = np.zeros(S_.n_ops)
            for i in range(S_.nb):
                c, s = S_.park[i]
                o = S_.op_of[i]
                out[b, o, 0] += c @ psi[i]
                out[b, o, 1] += s @ psi[i]
                cnt[o] += 1
            out[b] /= cnt[:, None]
            self.saved.append((S_, S, a, cnt, float(res.max())))
        return out

    def backward(self, g):
        """g [B, n_ops, 2] (dL/dpsi) -> dL/dimg [B, 3, 64, 64]"""
        gi = []
        for b, (S_, S, a, cnt, _) in enumerate(self.saved):
            ct = np.zeros((S_.nb, 3))
            for i in range(S_.nb):
                c, s = S_.park[i]
                o = S_.op_of[i]
                ct[i] = (g[b, o, 0] * c + g[b, o, 1] * s) / cnt[o]
            gf, gbx, gby, _ = vjp(S, a, ct, S_.Wt)
            acc = np.zeros((3, S_.imap.nr_i, S_.imap.nt_i))
            rr = S_.rows
            for i in range(S_.nb):
                sh = S_.shifts[int(S_.D["item_shift"][i])]
                acc += S_.imap.cells_T(unroll_grad(gf[i], sh, rr, False), unroll_grad(gby[i], sh, rr, True),
                                       unroll_grad(gbx[i], sh, rr, True))
            gi.append(acc)
        return np.array(gi)


def mec_psi(torch, layer, img, teeth=None):
    """torch wrapper: img tensor [B, 3, 64, 64] -> psi tensor [B, n_ops, 2], gradient through MECLayer.backward"""

    class F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            y = layer.forward(x.detach().cpu().double().numpy(), teeth)
            ctx.dev, ctx.dt = x.device, x.dtype
            return torch.as_tensor(y, dtype=x.dtype, device=x.device)

        @staticmethod
        def backward(ctx, gy):
            gx = layer.backward(gy.detach().cpu().double().numpy())
            return torch.as_tensor(gx, dtype=ctx.dt, device=ctx.dev)

    return F.apply(img)


# ============================================================================ check
def check(n_pix=4, seed=1):
    from mec.opt_bridge import image_from_holes
    rng = np.random.default_rng(seed)
    L = MECLayer(ops=[(-200.0, 200.0)], npos=2, tol=1e-13)
    t0 = time.time()
    S_ = L.stator(None)
    im = image_from_holes(S_.M.holes)[None].astype(float)
    print(f"stator setup {time.time() - t0:.1f} s")
    t0 = time.time()
    y = L.forward(im)
    t1 = time.time()
    g = np.zeros_like(y)
    g[0, 0, 0] = 1.0                                                     # d psi_d / d img
    gi = L.backward(g)
    print(f"psi_d {y[0, 0, 0]:.6f} Wb, psi_q {y[0, 0, 1]:.6f} Wb; forward {t1 - t0:.1f} s, backward {time.time() - t1:.2f} s")
    full_fd = []
    for freeze in (True, False):
        L.fix_aux = [{k: v for k, v in S_.imap.cells(im[0]).items() if k in ("nx", "ny", "mu_n")}] if freeze else None
        print(f"FD with normals / mu_n {'frozen (exact check)' if freeze else 'recomputed (neglected terms)'}:")
        _fd(L, im, gi, rng_seed=seed, n_pix=n_pix)


def _fd(L, im, gi, rng_seed, n_pix):
    rng = np.random.default_rng(rng_seed)
    cand = np.argwhere(((im[0, 0] > 0.05) & (im[0, 0] < 0.95)) | (np.hypot(im[0, 1], im[0, 2]) > 0.1))
    for (i, j) in cand[rng.choice(len(cand), n_pix, replace=False)]:
        for c in (0, 1, 2):
            h = 1e-5 if c == 0 else 1e-3
            p_, m_ = im.copy(), im.copy()
            p_[0, c, i, j] += h
            m_[0, c, i, j] -= h
            fd = (L.forward(p_)[0, 0, 0] - L.forward(m_)[0, 0, 0]) / (2 * h)
            ad = gi[0, c, i, j]
            print(f"  ch {c} pixel ({i},{j}): adjoint {ad: .5e}  FD {fd: .5e}  rel {abs(ad - fd) / max(abs(fd), 1e-14):.1e}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("--pix", type=int, default=4)
    a = ap.parse_args()
    check(a.pix)


if __name__ == "__main__":
    main()
