"""MTPA at a current amplitude from the MBGRN (Id, Iq) map: psi_d, psi_q by bicubic interpolation, torque swept over the
current angle (dense 1-D sweep, no optimiser). python mtpa.py map.csv 247"""
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline

R = pd.read_csv(sys.argv[1])
I = float(sys.argv[2])
p = 4
Id = np.sort(R.Id.unique()); Iq = np.sort(R.Iq.unique())
Z = lambda c: np.array([[R[(R.Id == d) & (R.Iq == q)][c].iloc[0] for q in Iq] for d in Id])
fd, fq = RectBivariateSpline(Id, Iq, Z("psi_d")), RectBivariateSpline(Id, Iq, Z("psi_q"))
beta = np.radians(np.linspace(0, 80, 1601))           # angle from the q axis towards -d
idv, iqv = -I * np.sin(beta), I * np.cos(beta)
T = 1.5 * p * (fd(idv, iqv, grid=False) * iqv - fq(idv, iqv, grid=False) * idv)
k = np.argmax(T)
print(f"I {I:.0f} A pk: T_max {T[k]:.2f} Nm at beta {np.degrees(beta[k]):.2f} deg (Id {idv[k]:.1f}, Iq {iqv[k]:.1f} A)")
pm = R[R.Id == 0].sort_values("Iq")
print("psi_m(Iq) = psi_d(Id 0) [mWb]:", " ".join(f"{q:.0f}:{v*1e3:.2f}" for q, v in zip(pm.Iq, pm.psi_d)))
