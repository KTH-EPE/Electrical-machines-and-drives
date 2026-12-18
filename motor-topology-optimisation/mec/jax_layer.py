# -*- coding: utf-8 -*-
"""
JAX interface of the MBGRN physics layer: rotor iron-fraction image -> (psi_d, psi_q, T_dq) at one operating point,
differentiable with jax.grad / jax.vjp, so a JAX (Flax / Equinox) VAE decoder can back-propagate through the
reluctance network.

How: jax.custom_vjp around jax.pure_callback. The forward pass runs the tested numpy / scipy solver (mec/homog.py,
mec/ref_pmsm.py) on the CPU and also returns the three adjoint gradients (implicit function theorem, one sparse solve
each, mec/grad_check.py checks them against finite differences); the backward pass contracts them with the cotangent.
So the gradient is exact for the discrete model, and there is no unrolling of the Newton iterations.

Limits of this version: CPU solver (scipy SuperLU) through a host callback - one design at a time (vmap runs
sequentially); a GPU-native batched solver (matrix-free CG / multigrid on the polar grid) is the next step.
Normals of partial cells are held fixed (computed from the reference image).

Install and self-test on a machine with JAX (not installable in the cloud session used to write this):
    pip install "jax[cpu]"
    python -m mec.jax_layer --selftest
"""
from __future__ import annotations

import argparse
import sys
from os.path import dirname, abspath

import numpy as np

sys.path.insert(0, dirname(dirname(abspath(__file__))))


def make_layer(M, Id, Iq):
    """M: calibrated RefPMSM. Returns layer(f_rotor) -> jnp.array([psi_d, psi_q, T_dq]) (f_rotor in the rotor frame)"""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    shape = M.f0[M.rotor_rows].shape
    out_sd = (jax.ShapeDtypeStruct((3,), jnp.float64), jax.ShapeDtypeStruct((3,) + shape, jnp.float64))
    state = {"a": None}

    def host(f):
        r, a = M.point(Id, Iq, a0=state["a"], f_rotor=np.asarray(f, float), grad=True)
        state["a"] = a                                    # warm start for the next call
        y = np.array([r["psi_d"], r["psi_q"], r["T_dq"]])
        G = np.stack([r["g_psi_d"], r["g_psi_q"], r["g_T"]])
        return y, G

    def call(f):
        return jax.pure_callback(host, out_sd, f)

    @jax.custom_vjp
    def layer(f):
        return call(f)[0]

    def fwd(f):
        y, G = call(f)
        return y, G

    def bwd(G, ct):
        return (jnp.tensordot(ct, G, axes=1),)

    layer.defvjp(fwd, bwd)
    return layer


def selftest(nth=144, hr=0.5, hs=0.5, sub=4, Id=-400.0, Iq=400.0):
    import jax
    import jax.numpy as jnp
    from mec.ref_pmsm import RefPMSM, steel_no30
    jax.config.update("jax_enable_x64", True)
    M = RefPMSM(nth, hr * 1e-3, hs * 1e-3, iron=steel_no30(), sub=sub)
    M.calibrate(verbose=False)
    layer = make_layer(M, Id, Iq)
    f0 = jnp.asarray(M.f0[M.rotor_rows])
    y = layer(f0)
    print("forward psi_d, psi_q [mWb], T [Nm]:", np.asarray(y[:2]) * 1e3, float(y[2]))
    loss = lambda f: layer(f)[2] - 10.0 * layer(f)[0]          # any scalar of the outputs
    g = jax.grad(loss)(f0)
    r, _ = M.point(Id, Iq, f_rotor=np.asarray(f0), grad=True)
    ref = r["g_T"] - 10.0 * r["g_psi_d"]
    err = float(jnp.max(jnp.abs(g - ref)) / jnp.max(jnp.abs(ref)))
    print(f"jax.grad vs numpy adjoint: max rel diff {err:.2e}")
    i, j = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    e = 1e-5                    # strongly nonlinear in f (B_fe^2 ~ 1/f^2): 1e-3 gives tens of % FD error (see grad_check.py)
    fp, fm = np.asarray(f0).copy(), np.asarray(f0).copy()
    fp[i, j] = min(fp[i, j] + e, 1.0)
    fm[i, j] = max(fm[i, j] - e, 0.0)
    fd = (float(loss(jnp.asarray(fp))) - float(loss(jnp.asarray(fm)))) / (fp[i, j] - fm[i, j])
    print(f"cell ({i},{j}): jax.grad {float(g[i, j]):.6e}, finite difference {fd:.6e}")
    # jax.grad and the numpy adjoint are the same numbers up to the Newton tolerance (~1e-8 seen on Windows)
    ok = err < 1e-6 and abs(float(g[i, j]) - fd) / abs(fd) < 1e-2
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
