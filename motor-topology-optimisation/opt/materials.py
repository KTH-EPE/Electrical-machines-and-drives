"""
Magnetic material model for the Newton solver: reluctivity nu(B^2) and d nu / d(B^2).

The BH table (H [A/m], B [T]) is taken from the pyleecan material (mat.mag.BH_curve),
optionally corrected for the lamination stacking factor Kf (homogenised B-H):
    B_eff(H) = Kf * B_steel(H) + (1 - Kf) * mu0 * H
Above the last table point the curve is continued with slope mu0 (as FEMM does).
Interpolation between table points (environment variable IMDQ_BH_INTERP, formerly IMQD_BH_INTERP):
    linear   (default) piecewise linear H(B) - what a sparse table means literally, and what
             Maxwell and JMAG do.  E.g. AEDT's M235-35A jumps from (12 kA/m, 1.8 T) to
             (1.5 MA/m, 3.8 T); PCHIP of H(B) bends far below that line (H(2.0 T) 39 kA/m vs
             161 kA/m linear), under-estimates saturation and gave +12 % torque at light load
             (IM2, 368 A, vs JMAG); linear: -1.6 ... -3 %.
    pchip    monotone PCHIP of H(B) (the default before 2026-10-13)
    pchip_bh monotone PCHIP of B(H), inverted numerically
nu(B^2) is then resampled densely and PCHIP-interpolated in B^2, so it stays smooth and positive.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.interpolate import PchipInterpolator

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0


class _Interp1D:
    """np.interp(b, x, y) as a picklable object (a lambda cannot go to the worker processes)"""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)

    def __call__(self, b):
        return np.interp(b, self.x, self.y)


class BHCurve:
    def __init__(self, H, B, Kf: float = 1.0, name: str = ""):
        H = np.asarray(H, float)
        B = np.asarray(B, float)
        idx = np.argsort(B)
        H, B = H[idx], B[idx]
        if B[0] > 0:
            H = np.r_[0.0, H]
            B = np.r_[0.0, B]
        keep = np.r_[True, np.diff(B) > 1e-9]
        H, B = H[keep], B[keep]
        if Kf < 1.0:
            B = Kf * B + (1 - Kf) * MU0 * H
        self.name = name
        self.Kf = Kf
        self.H_tab, self.B_tab = H, B
        # dense table of nu vs B^2 -> PCHIP in B^2 (smooth derivative for Newton)
        self.interp = os.environ.get("IMDQ_BH_INTERP", os.environ.get("IMQD_BH_INTERP", "linear")).strip().lower()
        if self.interp == "linear":
            self._HB = _Interp1D(B, H)
        elif self.interp == "pchip_bh":
            Hg = np.r_[0.0, np.geomspace(max(H[1], 1e-3) * 1e-3, H[-1], 4000)]
            Bg = PchipInterpolator(H, B)(Hg)
            self._HB = _Interp1D(Bg, Hg)
        elif self.interp == "pchip":
            self._HB = PchipInterpolator(B, H, extrapolate=False)
        else:
            raise ValueError("IMDQ_BH_INTERP must be pchip, linear or pchip_bh, not %r" % self.interp)
        Bmax = B[-1]
        Bd = np.r_[np.linspace(1e-4, Bmax, 400), Bmax + np.linspace(0.02, 4.0, 60)]
        Hd = self.H_of_B(Bd)
        nu = Hd / Bd
        nu[0] = nu[1]
        self._nu = PchipInterpolator(Bd ** 2, nu, extrapolate=True)
        self._dnu = self._nu.derivative()
        self._b2max = Bd[-1] ** 2
        self.nu_init = float(nu[np.argmin(np.abs(Bd - 0.5))])

    def H_of_B(self, B):
        B = np.asarray(B, float)
        H = np.empty_like(B)
        Bm, Hm = self.B_tab[-1], self.H_tab[-1]
        hi = B > Bm
        H[~hi] = self._HB(np.clip(B[~hi], 0, Bm))
        H[hi] = Hm + (B[hi] - Bm) * NU0
        return H

    def nu(self, b2):
        b2 = np.asarray(b2, float)
        out = self._nu(np.clip(b2, 1e-8, None))
        # beyond the dense table: exact air-line continuation
        far = b2 > self._b2max
        if np.any(far):
            Bf = np.sqrt(b2[far])
            out[far] = self.H_of_B(Bf) / Bf
        return out

    def dnu_db2(self, b2):
        b2 = np.asarray(b2, float)
        out = self._dnu(np.clip(b2, 1e-8, None))
        far = b2 > self._b2max
        if np.any(far):
            Bf = np.sqrt(b2[far])
            Bm, Hm = self.B_tab[-1], self.H_tab[-1]
            # nu = (Hm + (B-Bm) nu0)/B -> d nu/dB = (Bm nu0 - Hm)/B^2 ; d/d(B^2) = (.)/(2B)
            out[far] = (Bm * NU0 - Hm) / Bf ** 2 / (2 * Bf)
        return out


class LinearMaterial:
    def __init__(self, mur: float, name: str = ""):
        self.name, self.mur = name, mur
        self.nu_init = NU0 / mur

    def nu(self, b2):
        return np.full(np.shape(b2), NU0 / self.mur)

    def dnu_db2(self, b2):
        return np.zeros(np.shape(b2))


def from_pyleecan(mat, Kf: float = 1.0, linear: bool = False):
    """BHCurve (or LinearMaterial) from a pyleecan Material object."""
    mag = mat.mag
    if not linear and getattr(mag, "BH_curve", None) is not None:
        try:
            bh = np.asarray(mag.BH_curve.get_data(), float)
            if bh.ndim == 2 and bh.shape[0] > 3:
                return BHCurve(bh[:, 0], bh[:, 1], Kf=Kf, name=mat.name)
        except Exception:
            pass
    mur = getattr(mag, "mur_lin", None) or 1000.0
    return LinearMaterial(mur * Kf + (1 - Kf), name=mat.name)
