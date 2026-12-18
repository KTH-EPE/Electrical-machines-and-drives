# pmdq: IPMSM losses with the in-house FE in dq0 (EJ2201 Lecture 10)

The IPMSM counterpart of `IM/imdq`. It reuses the in-house sector FE of `IPMSM/opt` (`fem.py`, `geom.py`: one pole pair, sliding band, nonlinear Newton, linear magnets) and adds two things:

- **Iron loss** per region, computed with two models:
  - Bertotti, the same as the FEMM pipeline;
  - the NO25 datasheet loss table, as in imdq.
- **Magnet eddy-current loss**, computed the same way as the imdq cage segments.

IM files are not changed. `losstable.py` is copied unchanged from `IM/imdq`.

## Convention (same as `IM/imdq/cage.py`)

| | |
|---|---|
| angle | ϑ (vartheta) from the phase-a axis to the d axis. The d axis is the magnet axis of pole 0. |
| order | d, q, 0 |
| gain | 2/3, amplitude invariant (peak values) |
| space vector | g = g_d + j g_q = (g_α + j g_β) e^(−jϑ) |
| currents | i_a = i_d cos ϑ − i_q sin ϑ + i_0 (`transform.T_dq0_abc`) |

The d and q axes and the gain are the same as in the FEMM pipeline and in `opt/dq.py`, so I_d, I_q, ψ_d and ψ_q have the same values. ψ_0 is also reported: it is the 3rd-harmonic flux, which is not driven because the winding is star-connected.

## Files

| file | content |
|---|---|
| `transform.py` | `T_abc_dq0(ϑ)` and `T_dq0_abc(ϑ)` (Lecture 10, slides 27–28) |
| `machine.py` | `PMMachine(geometry_json)`: FE built straight from `jmag/kth_design/<name>_geometry.json`, using the real winding and L. Methods: `solve(i_dq0, ϑ)`, `flux_dq0`, `torque`, `point` (average over one slot pitch), `sixth` (n6 positions over T/6). |
| `ironloss.py` | `iron_loss(...)`: full-period waveforms from T/6 (stator wedge rotation, rotor T/6 periodicity), DFT, then Bertotti (kh, kc, ke of NO25.json) and the loss table per component. Regions: stator teeth, stator yoke, rotor ribs (outer 1.5 mm), rotor core. Values are raw (k_fe 1); × 1.7 for maps. |
| `magnetloss.py` | `MagnetLoss(mach, n_width).loss(sols, f_e, σ, mode, n_axial)`, with mode `rl` (resistance limited) or `reaction` (eddy-current reaction field, complex harmonic solve with the incremental stiffness), plus a 3-D end factor k_end(w, L/n_axial) |
| `losstable.py` | copy of `IM/imdq/losstable.py` |
| `run.py` | CLI over an ops CSV (`jmag/make_ops_kpi.py`) |

## Magnet eddy current, analogous to the cage segments

- **Harmonics seen by the magnets.** In the rotor frame the field repeats every T/6, so the magnets see 6m·f_e. With 72 slots and 8 poles the slot harmonics are 18 f_e and 36 f_e; the MMF harmonics give 6 f_e and 12 f_e.
- **Segments.** Every magnet element is a segment with a uniform axial current density, like the virtual bar segments in imdq.
- **Constraint.** The segments of one magnet are joined at both ends without resistance, so each magnet carries zero net current (2-D, infinite length).
- **Stator winding.** It is current-fed, so it is open at these harmonics.
- **`reaction` mode.** Per harmonic it solves

      (K + jωσ PᵀDP) a − σ PᵀDE v = −jωσ PᵀDP A0
      −jωσ EᵀDP a + σ EᵀDE v      =  jωσ EᵀD P A0

  with K the Newton (incremental) matrix of snapshot 0.
- **Low-σ check.** As σ → 0 it gives the same as `rl` (ratio 1.0000005 at σ = 1 kS/m).
- **Finite length.** k_end = 1 − (192 w / (π⁵ l)) Σ_odd tanh(nπl / 2w) / n⁵. This is the loss of a w × l plate under a uniform dB/dt relative to an infinite plate. w is the magnet width in the cross-section, l = L / n_axial.

## Use

```
cd IPMSM
python -m pmdq.run --geom jmag/kth_design/KTH_IPMSM_v2B_geometry.json --ops jmag/kth_design/ops_KTH_IPMSM_v2B_KPI.csv --out results/pmdq/KTH_IPMSM_v2B
```

Options:
- `--sigma`: default 1/1.5 µΩm = 667 kS/m; the JMAG V0 study used 750 kS/m.
- `--n_axial`, `--n_width`: segmentation.
- `--n6`: default 24.
- `--h_rotor`: default 0.6 mm.

Needs the `triangle` package or `opt/libtriangle.so` (`gcc -O2 -fPIC -shared -DTRILIBRARY -DANSI_DECLARATORS -DREAL=double -DVOID=void -o libtriangle.so triangle.c -lm`).

## Checks (2026-12-06, v2B)

- **No-load flux.** ψ_d at no load is 0.0726 Wb, the same as opt.
- **Torque vs FEMM.** KPI 27.96 vs 27.65 Nm; 100 kW points within 2 %.
- **Convergence at 100 kW, 20 300 rpm.**

  | rotor mesh | n6 | magnet loss rl / reaction | P_fe Bertotti |
  |---|---|---|---|
  | 1.2 mm | 24 | 2.0 / 1.6 W | 2398 W |
  | 0.6 mm | 24 | 2.0 / 1.6 W | 2392 W |
  | 0.6 mm | 48 | 2.0 / 1.6 W | 2397 W |
  | 0.4 mm | 24 | 2.1 / 1.6 W | 2388 W |

## Limits

- **Sinusoidal currents only.** PWM current ripple is not included. With sinusoidal currents the slot and MMF ripple in the buried magnets is only 1–3 mT, because the iron pole pieces shield them. PWM is expected to dominate the magnet loss: the next step is a stator-current harmonic source at the carrier sidebands, solved with the same reaction system.
- **Reaction system.** It uses one rotor position, with the incremental permeability of that position.
- **End factor.** k_end assumes a uniform dB/dt across the magnet.
