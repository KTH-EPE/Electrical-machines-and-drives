import sys, json, time, numpy as np
sys.path.insert(0, '.')
from mec.ref_pmsm import RefPMSM, steel_no30
grids = [(144, 0.5e-3, 0.5e-3), (216, 0.35e-3, 0.4e-3), (288, 0.25e-3, 0.3e-3), (432, 0.17e-3, 0.2e-3), (576, 0.125e-3, 0.15e-3)]
sub = int(sys.argv[1])
out = []
for nth, hr, hs in grids:
    t = time.time()
    M = RefPMSM(nth, hr, hs, iron=steel_no30(), sub=sub)
    pm = M.calibrate(verbose=False)
    r, _ = M.point(-400, 400)
    r2, _ = M.point(-80, 160)
    row = dict(nth=nth, hr=hr * 1e3, sub=sub, n=r['n'], psi_m=pm * 1e3, pd_hi=r['psi_d'] * 1e3, pq_hi=r['psi_q'] * 1e3, T_hi=r['T_dq'],
               pd_mid=r2['psi_d'] * 1e3, pq_mid=r2['psi_q'] * 1e3, T_mid=r2['T_dq'], t=time.time() - t)
    out.append(row)
    print(json.dumps(row), flush=True)
