# Three-tier MEC prototype (2026-12-07)

Code: `mec/lumped.py` (tier 1 `rotor_graph`, `stator_graph`; tier 3 `LumpedMEC`; `fit` for per-class factors).
Design: Project doc claude/MEC_three_tier_design_2026-12-07.md; figure mec/figures/three_tier.png.

Tier 1 (rotor, from the image, 0.1 mm raster of the whole rotor, ~10 s): thick iron = opening with a 4 mm disk; necks
(bridges / posts) = iron - thick, width = bottleneck of the best path between the two adjacent nodes, length = narrow part;
each thick region split into sectors (~5 mm) along its geodesic length with saturable links (q-axis paths); magnets (MMF +
permeance) between the sector nodes on their two sides; air pockets -> leakage; rotor surface bins -> air gap. Rotor core
(spans all poles) = 0; other poles mapped onto the window with sign (-1)^k.
Stator (from its description, not an image): tooth tip / root nodes per tooth, tooth body and yoke segment (NO25 B-H with
Kf 0.95), slot MMF from the conductor matrix [layer, slot, phase] (any layers / pitch), slot leakage, anti-periodic
closure over one pole. Air gap: tooth arc 1/g, slot opening with circular fringing, per rotor bin and rotor position.
Tier 3: magnetic scalar potential, Newton with line search, smooth (PCHIP) B(H); 6 rotor positions as the meshed MEC.

## V0 (run_v0.py), no calibration, against the meshed MEC on the FEMM grid (90 points, 288 x 0.25 mm)
| | lumped (tier 3) |
|---|---|
| tier-1 bridges / posts measured | 1.02-1.26 mm (V0 drawing 1.10 / 1.32 mm) |
| psi_m | 105.4 mWb (meshed fine 100.0, coarse 103.0, FEMM 98.5) |
| MTPA torque 247 A pk | 218.8 Nm (meshed 222.2, FEMM 222.3): -1.5 % |
| torque, \|I\| <= 300 A, T > 50 Nm | mean +1.3 %, max 7.8 %; psi_d / psi_q rmse 3.5 / 4.0 mWb |
| torque, whole map to 707 A | mean -1.2 %, max 17.8 % (low Iq with large -Id: +10..18 %; high Iq: -4..-7 %) |
| time | ~0.4 s per (Id, Iq) point (6 positions) vs 13 s (meshed 0.5 mm) / 73 s (meshed 0.25 mm) |
Calibrating per-class factors on 5 meshed points (psi_d, psi_q) did not improve the held-out map consistently (3 factors:
drive range mean +1.9 %, max 11.8 %; 8 factors drift to their bounds): the remaining errors are structural.

## Known limits / next
- Neck threshold: posts wider than the 4 mm opening are not separated (random opt design with 3.5-3.9 mm posts: one region,
  psi_m 13 vs 42 mWb). V0-like opt design: psi_m 106.8 vs 106.3 mWb, torque in the drive range mean -0.3 %, max 5.5 %.
  -> watershed segmentation of the iron on its distance transform (necks of any width at the saddles).
- Tier 2 used only as psi targets; next: per-element calibration from the meshed region fluxes (vertex differences).
- Cross-saturation at large -Id / low Iq and over-saturation at high Iq.
