# KTH_IPMSM V0 with the MBGRN (2026-12-07)

    python -m mec.pmsm_json data/machines/ODYSSEV_Gmix_N33_11t8p_L116_NO25.json --map --out mec/v0_mbgrn/V0_mbgrn_map.csv
    python mec/v0_mbgrn/mtpa.py mec/v0_mbgrn/V0_mbgrn_map.csv 247

Partial cells (sub 4), 288 x 195 cells (rotor 0.25 mm over the magnet zone, slots 0.3 mm), 55 872 unknowns, 6 rotor
positions per point, 42 points (Id -400..0, Iq 5..400 A), 69 s per point on one cloud core. Magnets Brm20 of the JSON
(NMF-37F_70C, 1.1824 T), stator NO25 with Kf 0.95, rotor Kf 1.

| check (FEMM V0 from the project notes) | MBGRN | FEMM |
|---|---|---|
| psi_m open circuit | 99.99 mWb partial (+1.5 %), 97.85 binary (-0.7 %) | 98.5 mWb |
| MTPA torque at 247 A pk | 222.18 Nm (direct solve at Id -168.0, Iq 181.1 A; map 222.39) | 222.3 Nm (EM) |
| MTPA torque at 241 A pk | 216.11 Nm (direct) | 216.1 Nm (shaft) |

FEMM V0 reference maps (from KTH_IPMSM_v0_inertia): femm_v0/.

## Against the FEMM V0 map (KTH_IPMSM_v0_inertia, 2026-12-07)
MBGRN re-run on the FEMM grid (Id -500..-5, Iq 5..500 A, 62.5 A steps, plus Id 0 for psi_m(Iq)): 90 points, 73 s each.

    python mec/v0_mbgrn/compare_femm.py src <FEMM run folder> <out> scipy|ipopt f1.csv f2.csv

| | MBGRN vs FEMM |
|---|---|
| torque, T > 50 Nm, \|I\| <= 300 A (drive range, I_lim 247 A) | mean -0.22 %, max 2.3 % |
| torque, T > 50 Nm, whole map (to 707 A) | mean -1.4 %, max 3.8 % (MBGRN low at high current) |
| psi_q / L_q median rel. | 1.8 % / 1.8 % |
| psi_m(Iq) | +1.5 % at 5 A, 0 at 125 A, -3.6 % at 500 A |
| max torque 247 A pk, 1200 V | -0.02 % below base, <= +0.22 % above; base 8800 vs 8700 rpm |
Envelope: IPOPT on kth-14888 (2026-12-07) and scipy in the cloud agree to 0.01 Nm; scipy also reproduces the stored FEMM IPOPT MaxTorque.csv to
0.01 Nm. IPOPT reference: run compare_femm.py with `ipopt` on the PC. MBGRN_maps/ holds FEMM's P_fe / P_PM / design
parameters only so that the envelope code runs.
