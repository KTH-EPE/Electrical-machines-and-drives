# (Copied unchanged from IM/imdq/losstable.py, 2026-12-06.)
"""
Iron loss density from a measured loss table P(f, B) [W/kg] (Epstein / SST datasheet, sinusoidal B).

Used by IronLossModel(table=...) per harmonic component: p = rho * P(f_k, B_k) for every frequency
component f_k and every field component (x, y) with peak amplitude B_k, as the coefficient model.

Interpolation in log space:
    per table frequency, log P over log B (linear between points); beyond the measured range the
    end slope d log P / d log B of the last points (clamped to [1.5, 2.5] below, [1.5, 4] above);
    between table frequencies linear in log f; below the lowest and above the highest frequency
    linear extrapolation in log f from the two outermost frequencies (slope clamped to [1, 2]:
    hysteresis ~ f ... classical eddy ~ f^2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class LossTable:
    def __init__(self, path, density=None):
        D = pd.read_csv(path, comment="#")
        self.density = float(density if density is not None else self._density_from_header(path))
        self.path = path
        self.freqs = np.array(sorted(D["f_Hz"].unique()), float)
        self.curves = []
        for f in self.freqs:
            d = D[D["f_Hz"] == f].sort_values("B_T")
            d = d[(d["B_T"] > 0) & (d["P_W_per_kg"] > 0)]
            x, y = np.log(d["B_T"].to_numpy()), np.log(d["P_W_per_kg"].to_numpy())
            s0 = np.clip(np.polyfit(x[:3], y[:3], 1)[0], 1.5, 2.5)
            s1 = np.clip(np.polyfit(x[-3:], y[-3:], 1)[0], 1.5, 4.0)
            self.curves.append((x, y, s0, s1))
        self.lf = np.log(self.freqs)
        self.k_hi = int(np.searchsorted(self.freqs, self.freqs[-1] / 2))  # e.g. 5 kHz .. 10 kHz

    def _logp(self, i, lb):
        """log P at table frequency i for log B values lb (end slopes beyond the measured range)."""
        x, y, s0, s1 = self.curves[i]
        g = np.interp(lb, x, y)
        lo, hi = lb < x[0], lb > x[-1]
        g[lo] = y[0] + s0 * (lb[lo] - x[0])
        g[hi] = y[-1] + s1 * (lb[hi] - x[-1])
        return g

    @staticmethod
    def _density_from_header(path):
        with open(path) as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                if "mass_density" in line:
                    return float(line.split("mass_density")[1].split()[0])
        raise ValueError("no mass_density in %s: pass density=" % path)

    def w_per_kg(self, f, B):
        """P [W/kg] at frequencies f [Hz] and peak flux densities B [T] (broadcast)."""
        f, B = np.broadcast_arrays(np.asarray(f, float), np.asarray(B, float))
        out = np.zeros(f.shape)
        ok = (f > 0) & (B > 1e-6)
        if not ok.any():
            return out
        lf, lb = np.log(f[ok]), np.log(B[ok])
        Gb = np.array([self._logp(i, lb) for i in range(len(self.freqs))])   # (nf, N)
        cols = np.arange(len(lf))
        i = np.clip(np.searchsorted(self.lf, lf) - 1, 0, len(self.lf) - 2)
        u = (lf - self.lf[i]) / (self.lf[i + 1] - self.lf[i])
        val = Gb[i, cols] * (1 - u) + Gb[i + 1, cols] * u
        lo, hi = lf < self.lf[0], lf > self.lf[-1]
        if lo.any():
            s = np.clip((Gb[1, lo] - Gb[0, lo]) / (self.lf[1] - self.lf[0]), 1.0, 2.0)
            val[lo] = Gb[0, lo] + s * (lf[lo] - self.lf[0])
        if hi.any():
            k = self.k_hi
            s = np.clip((Gb[-1, hi] - Gb[k, hi]) / (self.lf[-1] - self.lf[k]), 1.0, 2.0)
            val[hi] = Gb[-1, hi] + s * (lf[hi] - self.lf[-1])
        out[ok] = np.exp(val)
        return out

    def __call__(self, f, B):
        """loss density [W/m^3]."""
        return self.density * self.w_per_kg(f, B)
