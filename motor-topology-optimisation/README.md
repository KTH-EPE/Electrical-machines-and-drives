# Motor topology optimisation platform (ODYSSEV D5.5)

Research code of the motor topology optimisation platform developed at KTH in work package 5 of the Horizon Europe
project ODYSSEV (grant agreement 101192612), released with deliverable D5.5 *Motor Topology Optimization Platform
Development, second version*. The platform designs the rotor and stator cross-section of a 1.2 kV traction IPMSM
against vehicle-level requirements (0–100 km/h, base speed, current density, KPI efficiency, demagnetisation, rotor
stress) with stack length, magnet mass and WLTC motor loss as objectives.

**Status.** This is the D5.5 snapshot: research code run from Python scripts and the command line, without a
graphical user interface. A documented interface follows with D5.6.

## Contents

| folder | content |
|---|---|
| `opt/` | in-house 2-D nonlinear magnetostatic FE, core loss, centrifugal stress FE, parametric rotor, sizing of stack length and winding (IPOPT via CasADi), NSGA-II shape optimisation; see `opt/README.md` |
| `topo/` | rotor families and design rules, rotor images, topology-free search (parametric and latent), FE-in-the-loop evaluation, WLTC motor loss |
| `mec/` | meshed magnetic equivalent circuit (MEC) on a structured polar grid with partial cells, adjoint gradients, batched GPU solver, MEC layer for the VAE, lumped and hybrid MEC for comparison, variational autoencoder (VAE) surrogate |
| `pmdq/` | iron loss and magnet eddy-current loss of an IPMSM from the in-house FE in the dq0 frame; see `pmdq/README.md` |
| `jmag/` | export of a design to a geometry JSON (stator, coils, rotor pockets) |
| `data/` | reference machine V0 (geometry JSON and machine data), NO25 material data, WLTC Class 3 drive cycle |

The reference machine V0 (72 slots, 8 poles, OD 235 mm, L 116 mm) is included so that every part can be run.
Optimised designs, result databases, trained networks and cluster job scripts are not part of this release.

## Installation

Python 3.10. `requirements.txt` lists the pinned packages (`pip install -r requirements.txt`). The VAE and the GPU MEC
need PyTorch, the topology families need pyleecan 1.5.2. Nonlinear optimisation uses IPOPT through CasADi.

## Method in short

Two-stage data generation: the meshed MEC evaluates every design (flux-linkage maps, torque envelope, MEC iron loss),
the in-house FE a subset (losses, demagnetisation, stress). A VAE compresses the rotor image to a latent vector; its
co-energy head predicts the flux linkages, and the MEC layer, differentiated by the adjoint method, ties the network
to the physics. The meshed MEC follows the mesh-based generated reluctance network (MBGRN) of Amara and co-workers.
Details, accuracy and limitations are in the D5.5 report.

## License and acknowledgement

MIT License, see `LICENSE` in the repository root. This work has received funding from the European Union's Horizon
Europe research and innovation programme under grant agreement No 101192612 (ODYSSEV).
