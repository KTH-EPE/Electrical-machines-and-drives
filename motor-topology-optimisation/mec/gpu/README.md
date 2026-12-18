# Batched meshed MEC on GPU

`mec/gpu_solver.py`: the partial-cell MBGRN of `mec/homog.py` (`HomMBGRN`, stator curve on the stator cells as
`HomProblem2`) on the structured polar grid, written as stencil operations on `[batch, row, column]` arrays.
Many items (operating point x rotor position, later designs on a common grid) are solved in one call:

- residual `r = D^T (R phi - F) - la I_loop` and Jacobian-vector products by array slices (no sparse matrices);
- the Jacobian couples vertex rows i-1..i+1 and columns j-1..j+1 -> its three block diagonals come from 9 products
  (3 x 3 colouring, nx a multiple of 3) and are solved by a batched block-tridiagonal LU (dense nx x nx blocks,
  matrix products on the GPU) = exact Newton, per-item backtracking line search;
- backends numpy (CPU) or torch (CUDA), float64; the GPU job needs only numpy + torch.

`mec/gpu_batch.py`: `prepare` (CPU, emforge: JSON -> calibration, per-position material arrays, winding weights),
`collect` (Park, mean over the rotor positions -> psi_d, psi_q, T_dq), `compare` (against the CPU solver).

## Validation (cloud, numpy backend, 2026-12-08)
V0 coarse grid (144 x 129 cells, 18 432 unknowns):
- residual, Jacobian-vector product, the three block diagonals and r0 vs `HomMBGRN`: equal to 1e-15 (relative);
  block-tridiagonal solve residual 5e-13;
- Newton from zero (18-24 iterations, |r| / r0 < 1e-8) vs `JsonPMSM.point` (warm start): psi equal to 1e-9 relative,
  torque at (Id, Iq) = (-250, 250) A 325.3467 Nm both; against the CPU coarse map (`V0_coarse_cpu.csv`) |d T| 4e-8 Nm.
- numpy on one CPU core: 3.7 s per solve (dense blocks; the sparse CPU solver needs ~2.5 s) -> the point is the GPU.

## Files
- `V0_coarse_map.npz`: V0 batch, 90 points (FEMM grid, Id -500..0, Iq 5..562.5 A) x 6 positions = 540 solves.
- `V0_coarse_cpu.csv`: CPU coarse-map result on the same grid (16 s per point, one core).

## Arrhenius
`sbatch -A <gpu project> -p gpu --gpus 1 -t 00:30:00 -J mec_gpu mec/run_gpu_mec_arrhenius.sh`
(backend check against numpy, then the whole batch at chunk 64 / 128 / 256, collect, compare with the CPU map).
Memory ~4 nr nx^2 x 8 B per item (~85 MB on the V0 coarse grid; chunk 256 ~ 22 GB).

## Arrhenius GH200 result (job 6337942, 2026-12-08)
V0 coarse map, 540 solves, float64, Newton from zero (max 27 iterations), identical to the CPU solver (81 common points:
|d psi| < 1e-9 Wb, |d T| 8e-8 Nm):
| chunk | time | per solve | peak GPU memory |
|---|---|---|---|
| 64 | 37.6 s | 69.7 ms | 8 GB |
| 128 | 25.1 s | 46.4 ms | 16 GB |
| 256 | 21.0 s | 38.9 ms | 32 GB |
CPU solver: 2.65 s per solve on one core -> 68x one core. Per opt design (8 x 8 x 3 positions = 192 solves) ~7.5 s on one
GPU vs in-house FE 4.2 core-min (one 256-core node ~1 s per design): the GPU MEC is NOT faster than FE per node; in allocation
terms comparable (150 GPU-h ~ 7e4 designs, 7 000 core-h of FE ~ 1e5 designs). Its value: the physics layer on the same device
as the VAE (differentiable, no CPU round trip).
Open speed-ups: solve only the active (unconverged) items in late Newton iterations (iterations 20-27 ran full blocks for 1-25
items), warm start from neighbouring currents, chunk 512.

## After the speed-ups (job 6377887, commit a8f443e)
Active-item Newton + warm start from a bilinear interpolation of seed solutions: mean Newton 8.6 (was ~20), results identical
(81 common points |d T| 9e-8 Nm).
| chunk | time | per solve | peak GPU memory |
|---|---|---|---|
| 256 | 11.8 s | 21.9 ms | 32 GB |
| 512 | 10.6 s | 19.5 ms | 56 GB |
-> 2.0x the first version, 136x one CPU core. Per opt design (192 solves, one design per batch) ~4-5 s per GPU; 150 GPU-h
~ 1.1-1.35e5 designs / month (FE 7 000 core-h ~ 1e5). Still slower than one 256-core node running FE (~1 s per design).
Next: several designs per batch (common radial grid) to fill chunks of 512.

## Profiling and further attempts (2026-12-09, jobs 6379892-6381404)
Phases (chunk 512): block solve ~85 %, Jacobian blocks 8 %, line search 5 %, residual 2 %.
- stored block inverses (factor / apply, for Jacobian reuse and the adjoint): 25-29 ms per solve, slower than solve(S, [U r]);
- Jacobian reuse (chord): more Newton steps (10 -> 15-18), no gain (CPU test);
- banded L / U with per-row band-to-dense scatters: launch-bound, 27-32 ms; one scatter for all rows: back to 19.6 ms;
- float32 block solve (residual in float64, inexact Newton): same Newton count, results identical (|dT| 9e-8 Nm), 18.4 ms per
  solve at chunk 512 (-6 %), 38 GB.
Best: 18.4 ms per solve (fp32) / 19.6 ms (fp64), ~3.5 s per opt design per GPU. The remaining cost is the 128 sequential batched
144 x 144 solves of the block Thomas; next step would be a parallel-in-rows algorithm (cyclic reduction) or several designs per batch.

## Coarse vs fine grid on one GH200 (job 6609077, 2026-12-13)
V0, 90 points x 6 positions = 540 solves per grid, same job. Torque vs FEMM (mec/v0_mbgrn/femm_v0), T > 50 Nm, median / max.
| grid | unknowns | best per solve | per opt design (192 solves) | vs 1 CPU core | |I|<=300 A | |I|<=400 A | whole map |
|---|---|---|---|---|---|---|---|
| coarse 144 x 129, 0.5 mm | 18 432 | 18.9 ms (chunk 512) | ~3.6 s | ~140x (2.65 s) | 0.91 / 1.71 % | 1.06 / 2.30 % | 1.86 / 3.29 % |
| fine 288 x 205, 0.25 mm | 58 752 | 108.6 ms (chunk 128) | ~21 s | ~110x (~12 s) | 0.84 / 2.27 % | 1.17 / 3.36 % | 2.21 / 3.78 % |
fp32 block solve = fp64 results (identical torque), no speed gain here. GPU vs CPU coarse |dT| 9e-8 Nm.
Fine / coarse = 5.7x per solve (3.2x unknowns). On V0 the fine grid is not more accurate vs FEMM; it matters on
narrow-bridge families (psi_m family scan: coarse +9...14 %, fine ~3 % vs in-house FE).
