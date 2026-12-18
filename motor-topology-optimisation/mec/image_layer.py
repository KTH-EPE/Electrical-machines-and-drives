# -*- coding: utf-8 -*-
"""
Rotor image (VAE format) -> meshed-MEC cell arrays, and its transpose, for the differentiable MEC layer.

Image (mec/opt_bridge.image_from_holes, the VAE input / decoder output): 3 x 64 x 64 on the upper half pole in polar
coordinates, rows r in [R_i = 42 mm, R_r], columns phi in [0, tau/2] from the d axis; channels f (iron fraction),
Br_x, Br_y (pole frame, d axis = +x).
MEC grid (mec/pmsm_json.JsonPMSM): one pole, theta in [0, tau], d axis at tau/2, radial edges re; rotor rows below R_ro.

Map (linear in the image): every rotor cell is sub-sampled k x k (log r, uniform theta, as JsonPMSM._build); a sub-point at
pole angle phi = theta - tau/2 takes the image pixel at (r, |phi|) (mirror for the lower half: Br_y -> -Br_y), with
  Br_r = Fx cos(phi) + Fy sin(phi),  Br_t = -Fx sin(phi) + Fy cos(phi)   (F = (Br_x, s Br_y), s = sign(phi));
sub-points below R_i are iron between R_ri and R_ro (hub), as in JsonPMSM.classify; cell value = mean of its sub-points.
So f_cell = Pf img_f + cf, Br_r = Prx img_bx + Pry img_by, Br_t = Ptx img_bx + Pty img_by (sparse matrices); the gradient
w.r.t. the image is the transpose. Interface normals (first moment of the sub-sampled iron fraction) and mu_n (magnet
fraction |Br| / Br0) are computed from the image but held fixed in the gradient (as in mec/homog.py).
Rotor positions: rotor rows rolled by `shift` cells, Br sign flipped on the wrapped columns (anti-periodic), as
JsonPMSM.problem; the transpose rolls back.

    python -m mec.image_layer check     (V0: image map vs JsonPMSM cells; end-to-end d psi / d image pixel vs FD)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp

BR0 = 1.1823733271755525                      # remanence used by image_from_holes


class ImageMap:
    def __init__(self, M, nr_img=64, nt_img=64, R_i=42e-3, R_r=80.898036e-3, sub=6):
        self.M, self.nr_i, self.nt_i, self.R_i, self.R_r, self.k = M, nr_img, nt_img, R_i, R_r, sub
        rr = M.rotor_rows
        self.rows = rr
        nth, k = M.nth, sub
        u = (np.arange(k) + 0.5) / k
        th = (np.arange(nth)[:, None] + u[None, :]).ravel() * M.dth                 # [nth k]
        lr = np.log(M.re)
        rs = np.exp((lr[rr][:, None] + u[None, :] * np.diff(lr)[rr][:, None]).ravel())   # [nrr k]
        TH, RS = np.meshgrid(th, rs)                                               # [nrr k, nth k]
        phi = TH - M.tau / 2
        sgn = np.where(phi >= 0, 1.0, -1.0)
        a = np.abs(phi)
        img = (RS >= R_i) & (RS < R_r)
        ir = np.clip(((RS - R_i) / (R_r - R_i) * nr_img).astype(int), 0, nr_img - 1)
        it = np.clip((a / (M.tau / 2) * nt_img).astype(int), 0, nt_img - 1)
        pix = ir * nt_img + it
        nrr = len(rr)
        # cell index per sub-point: rows (nrr, k) x cols (nth, k)
        cidx = (np.arange(nrr)[:, None].repeat(k, 1).ravel()[:, None] * nth
                + np.arange(nth)[:, None].repeat(k, 1).ravel()[None, :])
        w = 1.0 / k ** 2
        m = img.ravel()
        ci, pj = cidx.ravel()[m], pix.ravel()[m]
        n_c, n_p = nrr * nth, nr_img * nt_img
        mk = lambda vals: sp.csr_matrix((vals, (ci, pj)), shape=(n_c, n_p))
        cs, sn, sg = np.cos(phi).ravel()[m], np.sin(phi).ravel()[m], sgn.ravel()[m]
        self.Pf = mk(np.full(ci.shape, w))
        self.Prx, self.Pry = mk(w * cs), mk(w * sg * sn)
        self.Ptx, self.Pty = mk(-w * sn), mk(w * sg * cs)
        hub = (~img) & (RS >= M.R_ri) & (RS < M.R_ro)
        self.cf = np.bincount(cidx.ravel(), weights=hub.ravel() * w, minlength=n_c)
        # for the normals: sub-point offsets and the sub-point -> pixel / cell maps
        rc = np.sqrt(M.re[rr] * M.re[rr + 1])
        ucol = np.tile(u - 0.5, nth)
        self.ox = np.repeat(rc, k)[:, None] * M.dth * ucol[None, :]
        self.oy = np.broadcast_to((np.tile(u - 0.5, nrr) * np.repeat(np.diff(M.re)[rr], k))[:, None], RS.shape)
        self.img_mask, self.pix, self.hub, self.cidx = img, pix, hub, cidx
        self.shape = (nrr, nth)

    # ------------------------------------------------------------------ forward / transpose (one design)
    def cells(self, im):
        """im [3, nr, nt] -> rotor-row arrays [nrr, nth]: f, Br_r, Br_t, nx, ny, mu_n (normals, mu_n: no gradient)"""
        f_i, bx, by = (np.asarray(im[c], float).ravel() for c in range(3))
        sh = self.shape
        f = (self.Pf @ f_i + self.cf).reshape(sh)
        br_r = (self.Prx @ bx + self.Pry @ by).reshape(sh)
        br_t = (self.Ptx @ bx + self.Pty @ by).reshape(sh)
        # normals from the first moment of the sub-sampled iron fraction
        fs = np.where(self.img_mask, f_i[self.pix], self.hub.astype(float))
        k, (nrr, nth) = self.k, sh
        blk = lambda Z: Z.reshape(nrr, k, nth, k)
        chi = blk(fs) - f[:, None, :, None]
        gx = (chi * blk(self.ox)).mean(axis=(1, 3))
        gy = (chi * blk(self.oy)).mean(axis=(1, 3))
        nrm = np.hypot(gx, gy)
        ok = nrm > 1e-15
        nx_ = np.where(ok, gx / np.where(ok, nrm, 1), 1.0)
        ny_ = np.where(ok, gy / np.where(ok, nrm, 1), 0.0)
        ms = np.where(self.img_mask, np.hypot(bx, by)[self.pix] / BR0, 0.0)
        ism = blk(ms).mean(axis=(1, 3))
        nonfe = 1 - f
        mur = self.M.mur_pm
        mun = np.where(nonfe > 1e-9, (ism * mur + (nonfe - ism)) / np.maximum(nonfe, 1e-12), 1.0)
        return dict(f=f, br_r=br_r, br_t=br_t, nx=nx_, ny=ny_, mu_n=np.clip(mun, 1.0, mur))

    def cells_T(self, gf, gbr, gbt):
        """transpose: cell gradients [nrr, nth] (f, Br_r, Br_t) -> image gradient [3, nr, nt]"""
        gf, gbr, gbt = (np.asarray(g, float).ravel() for g in (gf, gbr, gbt))
        out = np.stack([self.Pf.T @ gf, self.Prx.T @ gbr + self.Ptx.T @ gbt, self.Pry.T @ gbr + self.Pty.T @ gbt])
        return out.reshape(3, self.nr_i, self.nt_i)


def roll_items(arrs, shift, rows):
    """rotor rows of full-grid arrays rolled by shift (Br sign flip on the wrapped columns): JsonPMSM.problem"""
    out = {}
    for k, A in arrs.items():
        A = A.copy()
        A[rows] = np.roll(A[rows], shift, axis=1)
        if shift and k in ("br_r", "br_t"):
            A[rows, :shift] *= -1
        out[k] = A
    return out


def unroll_grad(g, shift, rows, is_br):
    """transpose of roll_items for one array (gradient on the full grid -> rotor rows at shift 0)"""
    g = g.copy()
    if shift and is_br:
        g[rows, :shift] *= -1
    return np.roll(g[rows], -shift, axis=1)


# ============================================================================ end-to-end check on V0
def check(n_pix=6, seed=0):
    from mec.opt_bridge import V0_JSON, image_from_holes
    from mec.pmsm_json import JsonPMSM
    from mec import gpu_batch
    from mec.gpu_solver import XP, Solver, Batch, linkage, _load
    from mec.mec_adjoint import vjp
    import tempfile, os
    rng = np.random.default_rng(seed)
    M = JsonPMSM(V0_JSON, 144, 0.5e-3, 0.5e-3, 4)
    t0 = time.time()
    im = image_from_holes(M.holes)          # JsonPMSM holes: pole frame (d = +x) [m], magnet angle = offset from d
    imap = ImageMap(M)
    C = imap.cells(im)
    rr = imap.rows
    print(f"image map built {time.time() - t0:.1f} s; rotor cells {imap.shape}")
    for key, ref in (("f", M.f0[rr]), ("br_r", M.Br_r0[rr]), ("br_t", M.Br_t0[rr])):
        d = np.abs(C[key] - ref)
        print(f"  {key}: mean |image map - JsonPMSM| {d.mean():.4f}, cells > 0.25: {(d > 0.25).mean() * 100:.2f} %")
    # batch with 2 items (one load point, 2 positions), materials from the image
    tmp = tempfile.mkdtemp()
    bpath = os.path.join(tmp, "b.npz")
    gpu_batch.prepare(V0_JSON, bpath, nth=144, hr=0.5e-3, hs=0.5e-3, Id="-250", Iq="250", npos=2, verbose=False)
    D = np.load(bpath, allow_pickle=True)
    xp = XP("numpy")
    G, sr, ss = _load(D, xp)
    shifts = M.shifts(2)
    nb = len(D["item_shift"])
    base = {k: D[f"sh_{n}"][0].copy() for k, n in (("f", "f"), ("nx", "nx"), ("ny", "ny"), ("mu_n", "mun"),
                                                   ("br_t", "brx"), ("br_r", "bry"))}

    def batch_of(Cc):
        full0 = {k: base[k].copy() for k in base}
        # stator / gap rows: unshifted base; rotor rows: image cells (normals and mu_n fixed from C)
        for k in ("f", "br_r", "br_t"):
            full0[k][rr] = Cc[k]
        for k, kk in (("nx", "nx"), ("ny", "ny"), ("mu_n", "mu_n")):
            full0[k][rr] = C[kk]
        it = []
        for b in range(nb):
            s = shifts[int(D["item_shift"][b])]
            it.append(roll_items(full0, s, rr))
        jz = -np.einsum("blz,lzij->bij", D["item_Jl"], D["wl"])
        st = np.broadcast_to(D["st"], jz.shape).copy()
        return Batch(xp, dict(f=np.array([i["f"] for i in it]), nxn=np.array([i["nx"] for i in it]),
                              nyn=np.array([i["ny"] for i in it]), mu_n=np.array([i["mu_n"] for i in it]),
                              brx=np.array([i["br_t"] for i in it]), bry=np.array([i["br_r"] for i in it]),
                              jz=jz, st=st))

    Wt = np.broadcast_to(D["Wt"], (nb,) + D["Wt"].shape).copy()
    ct = rng.standard_normal((nb, 3))

    def J_of(img, a0=None, tol=1e-13):
        Cc = imap.cells(img)
        S = Solver(xp, G, batch_of(Cc), sr, ss)
        a, res, its = S.solve(a0=a0, tol=tol, maxit=80)
        return float((ct * linkage(G, a, Wt)).sum()), S, a

    J0, S, a = J_of(im)
    t1 = time.time()
    gf, gbx, gby, _ = vjp(S, a, ct, Wt)
    gim = np.zeros_like(im, dtype=float)
    for b in range(nb):
        s = shifts[int(D["item_shift"][b])]
        gim += imap.cells_T(unroll_grad(gf[b], s, rr, False), unroll_grad(gby[b], s, rr, True),
                            unroll_grad(gbx[b], s, rr, True))
    print(f"J0 {J0:.6e}; adjoint + image transpose {time.time() - t1:.2f} s")
    # pixels near magnets / barriers (partial values or magnets)
    cand = np.argwhere(((im[0] > 0.05) & (im[0] < 0.95)) | (np.hypot(im[1], im[2]) > 0.1))
    picks = cand[rng.choice(len(cand), n_pix, replace=False)]
    print(f"{'ch':>3s} {'pixel':>9s} {'adjoint':>13s} {'FD':>13s} {'rel':>9s}")
    for (i, j) in picks:
        for c in (0, 1, 2):
            if c and np.hypot(im[1, i, j], im[2, i, j]) < 0.1:
                continue
            h = 1e-5 if c == 0 else 1e-3
            p_, m_ = im.astype(float).copy(), im.astype(float).copy()
            p_[c, i, j] += h
            m_[c, i, j] -= h
            fd = (J_of(p_, a0=a.copy())[0] - J_of(m_, a0=a.copy())[0]) / (2 * h)
            ad = gim[c, i, j]
            print(f"{c:3d} {f'({i},{j})':>9s} {ad:13.5e} {fd:13.5e} {abs(ad - fd) / max(abs(fd), 1e-14):9.2e}")


def _ang(M, kind, poly, off):
    """pole-frame magnetisation angle of a JsonPMSM hole (alpha = tau/2 + off in the global frame -> off in the pole frame)"""
    return off


def main():
    ap = argparse.ArgumentParser()
    sp_ = ap.add_subparsers(dest="cmd", required=True)
    c = sp_.add_parser("check")
    c.add_argument("--pix", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.pix)


if __name__ == "__main__":
    main()
