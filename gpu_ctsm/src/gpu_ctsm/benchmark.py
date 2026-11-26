"""Measure compilation and repeated forward/backward leaf throughput.

Use this for environment checks and regressions, not as a CTSM speedup claim.
Timings synchronize JAX work and keep input arrays resident on the device.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp

from .biogeophys.photosynthesis import LeafInputs, solve_c3_ball_berry


def _inputs(batch: int) -> LeafInputs:
    ones = jnp.ones((batch,), dtype=jnp.float64)
    return LeafInputs(
        par=ones * 900.0,
        vcmax=ones * 90.0,
        jmax=ones * 150.0,
        lmr=ones,
        fnps=ones * 0.1,
        gs0=ones * 100.0,
        gs1=ones * 9.0,
        gb=ones * 1.0e6,
        pressure=ones * 101325.0,
        co2=ones * 40.0,
        oxygen=ones * 21000.0,
        vapor=ones * 1000.0,
        leaf_temperature=ones * 298.15,
        co2_cpoint=ones * 4.0,
        kc=ones * 40.0,
        ko=ones * 30000.0,
    )


def measure(batch: int = 1024, repeats: int = 20) -> dict:
    """Return synchronized wall times in seconds for resident leaf arrays."""
    if batch < 1 or repeats < 1:
        raise ValueError("batch and repeats must be positive")
    jax.config.update("jax_enable_x64", True)
    inputs = jax.device_put(_inputs(batch))
    forward = jax.jit(lambda x: solve_c3_ball_berry(x).net)
    forward_backward = jax.jit(jax.value_and_grad(
        lambda vcmax: jnp.sum(solve_c3_ball_berry(inputs._replace(vcmax=vcmax)).net)
    ))

    def time_call(fn, arg):
        start = perf_counter()
        result = fn(arg)
        jax.block_until_ready(result)
        return perf_counter() - start

    compile_forward = time_call(forward, inputs)
    compile_backward = time_call(forward_backward, inputs.vcmax)
    steady_forward = [time_call(forward, inputs) for _ in range(repeats)]
    steady_backward = [time_call(forward_backward, inputs.vcmax) for _ in range(repeats)]
    return {
        "devices": [str(device) for device in jax.devices()],
        "jax_version": jax.__version__,
        "batch": batch,
        "repeats": repeats,
        "compile_forward_s": compile_forward,
        "compile_forward_backward_s": compile_backward,
        "median_forward_s": sorted(steady_forward)[len(steady_forward) // 2],
        "median_forward_backward_s": sorted(steady_backward)[len(steady_backward) // 2],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(measure(args.batch, args.repeats), indent=2))


if __name__ == "__main__":
    main()
