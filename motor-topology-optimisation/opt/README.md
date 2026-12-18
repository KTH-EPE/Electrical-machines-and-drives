# IPMSM rotor shape optimisation (KTH 1.2 kV, ODYSSEV WP5)

The request (2026-12-02) was a new rotor that meets six requirements:

- UCL mechanical limit, tightened by 10 %.
- 12 A rms/mm² at rated power.
- 0–100 km/h with the vehicle mass and the rotor inertia.
- Base speed at about 100 km/h.
- KPI efficiency above 95 %.
- Passes the demagnetisation test.

The objectives are the shortest stack and the least magnet.

The method is parametric shape optimisation (NSGA-II) of the V0 rotor topology: an outer V layer plus an inner U layer (bottom segment S and arm A), together with the stator slot size. Stack length and winding are solved for each cross-section.

**Update 2026-12-03: stack length at V0 level.** The user asked for L at V0 level, so L ≤ 122 mm (116 + 5 %). On the V0 slots, J ≤ 12 A/mm² alone needs about 180 mm. Two stator variables were therefore added (`geom.stator_variant`):
- `w_t`, parallel tooth width, range 3.0–4.9 mm (V0: 4.26 mm).
- `d_s`, slot bottom moved outwards, range 0–10 mm (V0: 0; yoke 21.2 mm at 0).

Unchanged: OD 235 mm, bore, tooth tips and slot opening, 72 slots / 8 poles and the winding. Slot fill raised from 0.34 to **0.37** (user, 2026-12-03); V0 resistance and copper area are rescaled by 0.34/0.37. Copper per coil side, resistance (end-winding part scaled with the coil radius) and motor mass follow the slot area. Example: V0 magnets with w_t 3.6 and d_s 6 (yoke 15.2 mm) at L 120 mm give J 10.1 A/mm² but KPI 94.85 %, so KPI is now the binding requirement.

| file | content |
|---|---|
| `geom.py` | pole-pair sector mesh: the V0 stator (a 15° wedge replicated, which gives an exact T/6 time symmetry) and the rotor pockets |
| `fem.py`, `pslg.py`, `materials.py` | in-house 2-D nonlinear magnetostatic FE (copied from IM/imqd, now IM/imdq), extended with linear magnets (`trimesh.py`: Triangle via the `triangle` package or a ctypes `libtriangle.so`) |
| `dq.py` | (Id, Iq) → ψd, ψq, torque, averaged over rotor positions; demag field H_par |
| `coreloss.py` | Bertotti coefficients a, b, c from the element-B harmonics over one electrical period, solving only 1/6 of the period. This is the same model as `src/femm_workflow.core_loss_coefficients`. |
| `stress.py` | plane-stress centrifugal FE of one pole with cyclic symmetry. Magnets are unbonded: their load acts on the outer long side of the pocket. |
| `rotor_param.py` | parametric rotor with 17 variables (plus the 2 stator variables in nsga2.py, 19 in total), mostly relative so that random samples are buildable: V wV, tV, phiV, hV (room for the outer void); S wS, tS, phiS, xS; A tA, hA, qA (clearance to the q-axis, sets the arm angle), gB, psiB (S-to-A step); posts D, C, B; bridge t_br. UCL-minimum fillets are fixed: R2.2 at A, R2.0 at E, R1.0 elsewhere. |
| `evaluate.py` | cross-section evaluation and sizing (L, Nt, a) |
| `nsga2.py` | NSGA-II with constrained domination; evaluations are cached in `<run>/evals/*.json`, so a run can be resumed |
| `pareto.py` | evals.csv, pareto.csv, pareto.png, pareto_rotors.png |
| `run_opt_arrhenius.sh` | Slurm job script |

## Validation in the cloud (2026-12-02)

**ψ and torque against the FEMM maps:**
- V0: 16 points.
  - ψd, ψq within 3 mWb.
  - Torque −4 … +1 % up to 313 A pk; −2 … −4 % at 500 A.
- v1: 8 points.
  - ψd within 1 mWb, ψq within 2.5 mWb.
  - Torque −6 … +2.5 %. The −6 % point (Id −514 A, Iq 43 A) is far from MTPA; near MTPA the error is ≤ 2.5 %.

**Core loss at the V0 KPI point** (Id −21 A, Iq 38 A, 10 753 rpm, k_fe 1):
- Ours with n6 12: 601 W.
- Ours with n6 24: 614 W.
- FEMM pipeline: 621 W.

**Stress at 24 360 rpm (FE value, h 0.1 mm):**

| layout | σ_FE |
|---|---|
| V0 | 1081 MPa (sharp corners; mesh-dependent) |
| v1 | 703 MPa |
| UCL-minimum | 740 MPa |

The FE is calibrated as σ_UCL = σ_FE × 336 / 740, so the UCL-minimum layout sits at 336 MPa. The limit is 336 / 1.1 = 305 MPa. On this scale v1 is 319 MPa, which exceeds the tightened limit: the hot spot is the 1.1 mm outer bridge at A, which v1 did not change.

**Whole chain on a V0-like rotor** (V0 magnets with the UCL fillets; 253 s per cross-section on one core), against the FEMM pipeline for V0:

| | this chain | FEMM pipeline (V0) |
|---|---|---|
| ψm | 0.099 Wb | 0.0985 Wb |
| T at 247 A, MTPA | 221.7 Nm | 223 Nm |
| base speed at 247 A | 8 900 rpm | 8 750–8 850 rpm |
| KPI-12, loss-minimising, k_fe 1.7 | 95.93 % (P_fe raw 640 W) | 96.01 % (621 W) |
| demag 150 °C, −Id / MTPA / SC | 1.11 / 1.19 / 0.95 | 1.09 / 1.23 / 0.99 |

The V0-like rotor itself is infeasible: σ_UCL is 394 MPa and the steady short circuit fails. On a fixed stator the binding pair is J ≤ 12 A/mm² at 100 kW, which needs L ≥ ~180 mm, against KPI > 95 %, which needs L ≤ ~165 mm because core loss grows with L.

## Assumptions

**Drive and windings**
- Drive: 1200 V, u_mod 0.95 (U_max 659 V pk); I_lim ≤ 282.8 A pk (200 A rms).
- Windings: N = Nt/a with a ∈ {1, 2, 4, 8}.
- R(120 °C) is scaled from V0: active part ∝ N²·L, end winding ∝ N².
- J = I_rms·(Nt/a)/A_cu, with A_cu = 7.53 mm² of copper per coil side (from V0).

**Vehicle and speed**
- Vehicle: `vehicle_model.py` unchanged, with m_em = 16.9 + 31.4·L/116 + magnets [kg].
- Rotor inertia J_em: rotor iron × Kf plus magnets, from the geometry, ∝ L; the shaft is 0.0033 kg m² × (L+120)/236.
- Base speed: 100 km/h = 8 448 rpm (k_gear 10) ± 5 %.
- Rated point: 100 kW at the actual base speed.

**Efficiency**
- KPI 12: 10 753 rpm, 27.5 Nm, loss-minimising (IPOPT), k_fe 1.7, bearing friction included.
- Magnet eddy loss is not included, as in the FEMM pipeline.

**Demagnetisation (150 °C)**
- Br × (1 − 0.0011·80); H_k = 410.4 kA/m (placeholder knee, as before).
- Three load cases: −Id at I_lim, MTPA at I_lim, and steady short circuit at I_ch = ψm/Ld.
- Demagnetised magnet area must be ≤ 0.1 %.

**Mechanics**
- Speed 24 360 rpm, unbonded magnets, free bore, NO25 (E 185 GPa, ν 0.3).
- One calibration factor is used for all hot spots. The final design should be re-checked by UCL.

**Pareto designs** go through the full FEMM / JMAG pipeline (`run_odyssev_gmix.py`, IPOPT, k_fe 1.7) before release.

## Surrogate of the cross-section FE (D5.5 AI framework, 2026-12-03)

Only the expensive step, `evaluate.section` (2-D FE: stress, dq maps, core-loss coefficients, demagnetisation), is learnt.
`surrogate.SurrogateSection.section(x)` returns the same dict, so `evaluate.objectives` (scaling-law sizing, IPOPT,
vehicle model) runs unchanged on it. Geometry checks, magnet area and stator properties stay exact.

| file | content |
|---|---|
| `sample_lhs.py` | space-filling training data: LHS of the 19 variables, filtered on the geometry checks (about 11 % of raw LHS points pass), evaluated with `section(skip_em_if=inf)` so that EM maps exist above the stress limit too; same `evals/<key>.json` format plus `source: "lhs"` |
| `run_lhs_arrhenius.sh` | Slurm job: `sbatch -A naiss2026-4-1005-cpu -p cpu -N 1 -c 256 -t 06:00:00 -J ipm_lhs opt/run_lhs_arrhenius.sh lhs_run1` |
| `build_dataset.py` | `evals/*.json` of one or more runs (NSGA-II and LHS) -> `<out>.npz` + `<out>.json` |
| `surrogate.py` | `train`: MLP for stress (log) and rotor inertia; dq maps + core-loss coefficients + demag compressed by PCA, then MLP; metrics on a test split (`--lhs-test-only`), parity plot; `--n-train` for a learning curve. `e2e`: FE section vs surrogate section, both through `objectives` (needs casadi) |

Workflow: `run_lhs_arrhenius.sh lhs_run1` (and `run_opt_arrhenius.sh opt_run2`) ->
`python -m opt.build_dataset results/opt_run2 results/lhs_run1 --out results/dataset_v1` ->
`python -m opt.surrogate train results/dataset_v1.npz --out results/surr_v1 --lhs-test-only` ->
`python -m opt.surrogate e2e results/dataset_v1.npz results/surr_v1 --runs results/opt_run2 results/lhs_run1`.
Tested in the cloud on synthetic data only (no `triangle` / `casadi` there); the FE part runs on Arrhenius.
