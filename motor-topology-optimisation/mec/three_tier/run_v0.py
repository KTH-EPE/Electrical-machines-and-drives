"""Three-tier MEC prototype on KTH_IPMSM V0: tier 1 (region graph from the rotor image + stator description) and the
lumped tier 3 against the meshed MEC map on the FEMM grid (mec/v0_mbgrn/MBGRN_points.csv). Run from IPMSM/:
    python mec/three_tier/run_v0.py"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from mec.pmsm_json import JsonPMSM
from mec.lumped import rotor_graph, stator_graph, LumpedMEC
HERE = os.path.dirname(os.path.abspath(__file__))
M = JsonPMSM(os.path.join(HERE, "..", "..", "data", "machines", "ODYSSEV_Gmix_N33_11t8p_L116_NO25.json"), 144, 0.5e-3, 0.5e-3, 4)
G = rotor_graph(M, verbose=True); stator_graph(G, M)
L = LumpedMEC(G, M); print("psi_m lumped %.2f mWb" % (L.calibrate() * 1e3))
R = pd.read_csv(os.path.join(HERE, "..", "v0_mbgrn", "MBGRN_points.csv"))
rows, t0 = [], time.time()
for _, r in R.iterrows():
    q = L.point(r.Id, r.Iq)
    rows.append(dict(Id=r.Id, Iq=r.Iq, mb_d=r.psi_d, mb_q=r.psi_q, mb_T=r.T_dq, lp_d=q["psi_d"], lp_q=q["psi_q"], lp_T=q["T_dq"]))
D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "lumped_uncal.csv"), index=False)
print("%d points, %.2f s per point" % (len(D), (time.time() - t0) / len(D)))
for lab, h in (("|I|<=300", D[np.hypot(D.Id, D.Iq) <= 300]), ("all", D)):
    big = np.abs(h.mb_T) > 50
    print(lab, "psi_d rmse %.2f mWb, psi_q rmse %.2f mWb, T (T>50) mean %+.2f %%, max %.2f %%" % (
        1e3 * np.sqrt(np.mean((h.lp_d - h.mb_d) ** 2)), 1e3 * np.sqrt(np.mean((h.lp_q - h.mb_q) ** 2)),
        100 * np.mean(h.lp_T[big] / h.mb_T[big] - 1), 100 * np.max(np.abs(h.lp_T[big] / h.mb_T[big] - 1))))
print("MTPA 247 A: lumped %.2f Nm (meshed 222.18, FEMM 222.3)" % L.point(-168.0, 181.1)["T_dq"])
