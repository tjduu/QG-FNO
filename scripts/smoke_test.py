"""Fast synthetic checks for the differentiable QG weather-training stack."""

import os
import sys
import math
from time import perf_counter

from qg_closure.precision import (
    COMPLEX_DTYPE,
    ENABLE_X64,
    MIXED_PRECISION,
    REAL_DTYPE,
)
import jax
import jax.numpy as jnp

from qg_closure.core.grid import Grid
from qg_closure.core.mechanisms import (
    QGDynamicsWithFourierSmoothing,
    SpectralFilter,
)
from qg_closure.core.model import Model
from qg_closure.core.timesteppers import AB3
from qg_closure.ml.nn import JamesNet
import keras


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    backend = jax.default_backend()
    devices = jax.devices()
    print(f"JAX version: {jax.__version__}")
    print(f"Keras version: {keras.__version__}")
    print(f"Backend: {backend}")
    print(f"Devices: {devices}")
    print(f"Precision: x64={ENABLE_X64}, mixed_bfloat16={MIXED_PRECISION}")

    if os.environ.get("QG_REQUIRE_GPU", "1") == "1":
        require(backend == "gpu", f"Expected a GPU backend, got {backend!r}")

    grid = Grid(
        64,
        L_x=1e6,
        L_y=1e6,
        r_d=15000.0,
        H_1=500.0,
        H_2=5000.0,
    )
    dt = 7200.0
    dynamics = QGDynamicsWithFourierSmoothing(
        grid, dt, U_1=0.025, beta=1e-11, gamma=7e-8
    )
    model = Model(
        grid,
        {"QG": dynamics, "spectral_filter": SpectralFilter(grid)},
        AB3(dt),
    )

    key = jax.random.key(7)
    q = jax.random.normal(key, (2, 64, 64), dtype=REAL_DTYPE) * 1e-7
    qh = jnp.fft.rfft2(q).astype(COMPLEX_DTYPE)
    qh = qh.at[:, 0, 0].set(0)

    ph = grid._ph_from_qh(qh)
    reconstructed = grid._qh_from_ph(ph)
    inversion_error = (
        jnp.linalg.norm(reconstructed - qh) / jnp.linalg.norm(qh)
    )
    inversion_error = float(jax.device_get(inversion_error))
    inversion_tolerance = 1e-10 if ENABLE_X64 else 2e-5
    require(
        inversion_error < inversion_tolerance,
        f"PV inversion error {inversion_error:.3e} exceeds "
        f"{inversion_tolerance:.3e}",
    )
    print(f"PV inversion relative error: {inversion_error:.3e}")

    rhs = dynamics._rhs(qh)
    require(bool(jax.device_get(jnp.all(jnp.isfinite(rhs)))), "QG RHS is not finite")
    require(rhs.dtype == COMPLEX_DTYPE, f"Unexpected RHS dtype: {rhs.dtype}")

    qh_norm = jnp.sqrt(jnp.mean(jnp.abs(qh) ** 2))

    def rollout_loss(scale):
        initial_qh = scale * qh
        zeros = jnp.zeros_like(initial_qh)
        state = (
            initial_qh,
            zeros,
            zeros,
            jax.random.key(11),
            jnp.asarray(0),
            zeros,
            (),
            (),
            zeros,
            (),
            (),
        )
        final_state, _ = model.integrate(state, length=12)
        return jnp.mean(jnp.abs(final_state[0] / qh_norm) ** 2)

    compiled_value_and_grad = jax.jit(jax.value_and_grad(rollout_loss))
    start = perf_counter()
    rollout_value, rollout_grad = compiled_value_and_grad(
        jnp.asarray(1.0, dtype=REAL_DTYPE)
    )
    rollout_value.block_until_ready()
    compile_and_run_seconds = perf_counter() - start
    rollout_value = float(jax.device_get(rollout_value))
    rollout_grad = float(jax.device_get(rollout_grad))
    require(math.isfinite(rollout_value), "Rollout loss is not finite")
    require(math.isfinite(rollout_grad), "Rollout gradient is not finite")
    require(abs(rollout_grad) > 0, "Rollout gradient unexpectedly vanished")
    print(
        "12-step differentiable rollout: "
        f"loss={rollout_value:.6e}, grad={rollout_grad:.6e}, "
        f"compile+run={compile_and_run_seconds:.2f}s"
    )

    closure = JamesNet(
        (4, 64, 64),
        2,
        batch_normalisation=True,
        hidden_layers=6,
        kernel_size=5,
    )
    network_input = jnp.zeros((1, 4, 64, 64), dtype=REAL_DTYPE)
    output, _ = closure.stateless_call(
        closure.trainable_variables,
        closure.non_trainable_variables,
        network_input,
    )
    output.block_until_ready()
    require(bool(jax.device_get(jnp.all(jnp.isfinite(output)))), "NN output is not finite")
    print(
        f"Closure policy={closure.dtype_policy}, output dtype={output.dtype}, "
        f"parameters={closure.count_params():,}"
    )
    print("Synthetic smoke test: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Synthetic smoke test: FAIL: {exc}", file=sys.stderr)
        raise
