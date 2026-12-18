# Figures

## architecture.svg / .png: KTH topology-free design framework (status D5.5, 2026-12-12)

Caption (for D5.5):

> **Figure X.** KTH topology-free design framework for the 1.2 kV IPMSM, status at D5.5 (M12). Solid elements are
> implemented; dashed elements are planned for D5.6.
> **(A) Data generation and two-stage analysis on NAISS Arrhenius.** Parametric rotor families (V, bar B, V+B, U and V+U;
> 2,000 designs each) are generated with manufacturing rules (minimum bridge and web 1.0 mm, fillets, magnet fit) and a
> centrifugal stress check at 24,360 rpm, and rasterised into a half-pole image (iron fraction f, magnet remanence Br).
> Stage 1: a partial-cell meshed magnetic equivalent circuit (MEC) on the same grid gives ψd, ψq and torque on an 8 × 8 (id, iq)
> grid and an iron-loss estimate for every design (torque vs FEMM on the reference machine V0: median 0.8 %, maximum 2.7 %;
> vs in-house FE on the optimisation designs: median 1.5 %, Spearman 0.99). Stage 2: in-house FE on a random subset of
> 100 designs per family gives the flux-linkage maps, core loss (k_fe = 1.7) and the sizing by IPOPT (stack length, turns,
> KPI-12 efficiency, WLTC Class 3 energy, 1,200 V limit, demagnetisation at 150 °C).
> **(B) Physics-informed conditional VAE and design search.** An encoder–decoder on the rotor image, with the stator tooth
> width and slot depth as condition. A co-energy head W′(id, iq) is trained on the MEC maps of all designs (ψ = ∇W′,
> reciprocity built in) and a residual head corrects it towards the FE labels; on the optimisation dataset, 100 FE labels
> with the MEC give the torque accuracy (≈ 2 %) that an FE-only VAE reaches with about 15,000. The VAE serves as an
> electromagnetic surrogate in an NSGA-II search over the family parameters with FE demagnetisation and stress in the
> loop; Pareto candidates are verified by the full FE chain. At equal compute (≈ 35 min on 256 cores) the same search with
> FE in the loop reached a higher hypervolume (0.705 vs 0.666), and the best FE-verified design (84.8 mm, 1.048 kg magnet)
> dominates the previous optimum v2A (88.0 mm, 1.063 kg). Planned (dashed): an MEC solve of the decoded image with adjoint
> gradients into the decoder, latent-space search for topologies beyond the families, and active learning.

Family names: B = bar (internal key `S`, two flat magnets either side of the centre post, axis 60-100 deg from the d-axis),
V+B = `VS` (see topo/families2.py `LABEL`).

## three_tier.svg / .png: three-tier MEC (image recognition -> meshed MEC -> lumped MEC, model reduction)
