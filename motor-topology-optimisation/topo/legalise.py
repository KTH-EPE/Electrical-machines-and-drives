# -*- coding: utf-8 -*-
"""
Decoded rotor image -> manufacturable pocket layout (topo.core pocket list), "iron free, magnets as blocks":

1. full pole: the half-pole image (r 38..80.9 mm, theta 0..22.5 deg; channels f, Br_x, Br_y) mirrored to -22.5 deg
   (Br_y odd), pixel centres in x, y [mm];
2. magnets: connected regions of |Br| > br_min -> one rectangular block each (principal axes, robust extents),
   magnetisation = the short axis with the sign of the decoded Br;
3. end voids: air beyond each short end of a block, inside the block's slab, as a quadrilateral sharing the end
   edge of the block exactly (FE-safe, magnet held on its long sides by the steel as in the parametric rotors);
4. free barriers: air regions away from the magnets -> simplified polygons (flux barriers without magnets);
5. rules: everything pulled radially below R_r - bridge, above R_i + hub, inside the pole minus the interpolar margin;
   free barriers kept a web away from the magnet pockets; tiny regions dropped; topo.core.checks_generic at the end.

    pk, info = legalise(img)                   # img [3, 64, 64] (topo images, R_i 38 mm)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from topo.core import R_R, R_I, RULES, POLE, checks_generic

IMG_RI = 38.0


def grid(nr=64, nt=64, r0=IMG_RI, r1=R_R):
    r = r0 + (np.arange(nr) + 0.5) * (r1 - r0) / nr
    t = (np.arange(-nt, nt) + 0.5) * np.radians(POLE) / nt
    T, R = np.meshgrid(t, r)
    return R, T, (r1 - r0) / nr, np.radians(POLE) / nt


def full_pole(img):
    f, bx, by = img
    return np.concatenate([f[:, ::-1], f], 1), np.concatenate([bx[:, ::-1], bx], 1), np.concatenate([-by[:, ::-1], by], 1)


def _clip_radial(z, r_lo, r_hi, t_max):
    r, t = np.abs(z), np.angle(z)
    return np.clip(r, r_lo, r_hi) * np.exp(1j * np.clip(t, -t_max, t_max))


def _block(X, w, B):
    """weighted pixel cloud -> centre c, long axis u, short axis n (towards decoded Br), half length l, half thickness t"""
    c = np.average(X, axis=0, weights=w)
    C = np.cov((X - c).T, aweights=w)
    ev, V = np.linalg.eigh(C)
    u, n = V[:, 1], V[:, 0]
    pu, pn = (X - c) @ u, (X - c) @ n
    l = 0.5 * (np.percentile(pu, 99) - np.percentile(pu, 1))
    t = 0.5 * (np.percentile(pn, 99) - np.percentile(pn, 1))
    c = c + u * 0.5 * (np.percentile(pu, 99) + np.percentile(pu, 1)) + n * 0.5 * (np.percentile(pn, 99) + np.percentile(pn, 1))
    if np.dot(n, B) < 0:
        n = -n
    return c, u, n, l, t


def legalise(img, br_min=0.5, f_air=0.5, rules=RULES, min_mag_mm2=6.0, min_void_mm2=3.0, px_pad=0.5):
    R, T, dr, dt = grid(img.shape[1], img.shape[2])
    f, bx, by = full_pole(np.asarray(img, float))
    X = np.c_[(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]
    area_px = (R * dt * dr).ravel()
    th_max = np.radians(POLE) - rules["interpolar"] / R_R * 1.2
    r_hi, r_lo = R_R - rules["bridge"] - 0.05, R_I + rules["hub"] + 0.05
    mag = np.hypot(bx, by) > br_min
    mag = ndi.binary_opening(mag, iterations=1)
    lab, nm = ndi.label(mag, structure=np.ones((3, 3)))
    pk, info = [], dict(magnets=0, end_voids=0, barriers=0, dropped=[])
    slabs, void_owner = [], []
    for k in range(1, nm + 1):
        sel = (lab == k).ravel()
        A = area_px[sel].sum()
        if A < min_mag_mm2:
            info["dropped"].append(("magnet", float(A)))
            continue
        B = np.array([bx.ravel()[sel].mean(), by.ravel()[sel].mean()])
        c, u, n, l, t = _block(X[sel], area_px[sel], B)
        l += px_pad * 0.5 * dr
        t = max(t, rules["mag_min"][0] / 2)
        # shrink the block until it is inside the allowed annulus / pole
        for _ in range(30):
            P = np.array([c + s1 * l * u + s2 * t * n for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            z = P[:, 0] + 1j * P[:, 1]
            if np.all(np.abs(z) <= r_hi) and np.all(np.abs(z) >= r_lo) and np.all(np.abs(np.angle(z)) <= th_max):
                break
            l *= 0.95
        else:
            info["dropped"].append(("magnet_outside", float(A)))
            continue
        if 2 * l < rules["mag_min"][1]:
            info["dropped"].append(("magnet_short", float(2 * l)))
            continue
        crossing = z.imag.min() < -1e-6 and z.imag.max() > 1e-6       # one magnet across the d axis: +x by symmetry
        pk.append(("magnet", z, 0.0 if crossing else float(np.arctan2(n[1], n[0]))))
        info["magnets"] += 1
        slabs.append((c, u, n, l, t))
    # end voids: air in the slab |n.(x - c)| <= t beyond each end, contiguous from the end, a web away from other pockets
    from topo.core import _dense
    air_all = (f.ravel() < f_air) & ~mag.ravel()
    owner = [i for i in range(len(slabs))]
    for im, (c, u, n, l, t) in enumerate(slabs):
        pu, pn = (X - c) @ u, (X - c) @ n
        inslab = np.abs(pn) <= t + 0.5 * dr
        others = [_dense(z, 0.2) for j, (k, z, _) in enumerate(pk) if not (k == "magnet" and j == im) and k == "magnet"]
        others += [_dense(z, 0.2) for (k, z, _), o in zip(pk[len(slabs):], void_owner) if o != im]
        O = np.concatenate(others) if others else np.zeros(0, complex)
        for s_ in (-1, 1):
            sel_e = air_all & inslab & (s_ * pu > l)
            if not sel_e.any():
                continue
            d = np.sort(s_ * pu[sel_e] - l)
            gaps = np.where(np.diff(d) > 0.8 * dr)[0]
            e = d[gaps[0]] + 0.5 * dr if len(gaps) else d[-1] + 0.5 * dr
            if d[0] > 1.5 * dr or e < 0.5:
                continue
            for _ in range(60):
                Q = np.array([c + s_ * l * u - t * n, c + s_ * (l + e) * u - t * n, c + s_ * (l + e) * u + t * n, c + s_ * l * u + t * n])
                zq = Q[:, 0] + 1j * Q[:, 1]
                ok = np.all(np.abs(zq) <= r_hi) and np.all(np.abs(zq) >= r_lo) and np.all(np.abs(np.angle(zq)) <= th_max)
                if ok and len(O):
                    dq = _dense(zq, 0.2)
                    far = dq[np.abs((np.c_[dq.real, dq.imag] - c) @ u) > l + 0.3]       # not the shared end edge
                    ok = len(far) == 0 or np.min(np.abs(far[:, None] - O[None, :])) >= rules["web"] + 0.05
                if ok:
                    break
                e *= 0.92
            else:
                continue
            if e >= 0.5:
                pk.append(("void", zq, None))
                void_owner.append(im)
                info["end_voids"] += 1
    # free barriers: air not belonging to a magnet slab neighbourhood, kept a web away from the magnet pockets
    occ = np.zeros(len(X), bool)
    for kind, z, _ in pk:
        from matplotlib.path import Path
        occ |= Path(np.c_[z.real, z.imag]).contains_points(X, radius=1e-9)
    occ = occ.reshape(f.shape)
    web_px = int(np.ceil((rules["web"] + 0.5) / min(dr, IMG_RI * dt)))
    keep_out = ndi.binary_dilation(occ | mag, iterations=web_px)
    air = (f < f_air) & ~keep_out
    air = ndi.binary_opening(air, iterations=1)
    lab, nv = ndi.label(air, structure=np.ones((3, 3)))
    from skimage import measure
    for k in range(1, nv + 1):
        m = lab == k
        A = area_px[m.ravel()].sum()
        if A < min_void_mm2:
            continue
        cs = measure.find_contours(np.pad(m.astype(float), 1), 0.5)
        if not cs:
            continue
        cc = max(cs, key=len) - 1                              # (row = r index, col = theta index)
        cc = measure.approximate_polygon(cc, tolerance=0.6)
        rr = IMG_RI + (cc[:, 0] + 0.5) * dr
        tt = (cc[:, 1] - img.shape[2] + 0.5) * dt
        z = _clip_radial(rr * np.exp(1j * tt), r_lo, r_hi, th_max)
        if len(z) >= 4 and abs(0.5 * np.sum(z.real * np.roll(z.imag, -1) - np.roll(z.real, -1) * z.imag)) > min_void_mm2:
            pk.append(("void", z[:-1] if abs(z[0] - z[-1]) < 1e-9 else z, None))
            info["barriers"] += 1
    if not any(k == "magnet" for k, _, _ in pk):
        return None, dict(info, viol=dict(magnets=1.0))
    viol, meas = checks_generic(pk, rules)
    info.update(viol=viol, geom=meas, ok=max(viol.values()) <= 0)
    return pk, info
