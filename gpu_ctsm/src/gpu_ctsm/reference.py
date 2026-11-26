"""Compare FATES scalar reference cases against the JAX leaf kernels.

The input is JSON with a top-level ``cases`` list. Each case names a function
from :mod:`gpu_ctsm.leaf`, provides JSON-valued arguments, and supplies the
Fortran result. Cases can contain arrays for batches. Optional ``rtol`` and
``atol`` apply to the whole case. For functions with multiple results, use an
equally sized list in ``expected``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .biogeophys import leaf
from .biogeophys.photosynthesis import LeafInputs, solve_c3_ball_berry, solve_leaf
from .biogeophys import rates


FUNCTIONS = {
    name: getattr(leaf, name)
    for name in (
        "saturation_specific_humidity",
        "rubisco_c3",
        "electron_transport_fvcb",
        "rubp_c3",
        "rubp_c4",
        "pep_c4",
        "constrained_vapor_pressure",
        "velocity_to_molar_conductance",
        "leaf_humidity_stomatal_resistance",
        "stomatal_conductance_ball_berry",
        "stomatal_conductance_medlyn",
    )
}
FUNCTIONS.update({
    name: getattr(rates, name)
    for name in (
        "temperature_activation",
        "temperature_inhibition",
        "canopy_gas_parameters",
        "maintenance_respiration_ryan",
        "maintenance_respiration_atkin",
        "decay_coefficient_vcmax",
        "low_storage_respiration_factor",
    )
})


def _numeric_inputs(values):
    return {
        key: None if value is None else jnp.asarray(value, dtype=jnp.float64)
        for key, value in values.items()
    }


def compare_fixture(path: str | Path) -> list[str]:
    """Return readable failures; an empty list means every case matched."""
    jax.config.update("jax_enable_x64", True)
    path = Path(path)
    payload = json.loads(path.read_text())
    if not isinstance(payload.get("cases"), list):
        raise ValueError("fixture must have a 'cases' list")
    failures = []
    for index, case in enumerate(payload["cases"]):
        name = case["function"]
        if name not in FUNCTIONS and name not in (
            "solve_c3_ball_berry", "solve_leaf", "leaf_biophysical_rates"
        ):
            raise ValueError(f"case {index}: unsupported function {name!r}")
        raw_inputs = case["inputs"]
        options = case.get("options", {})
        if name in ("solve_c3_ball_berry", "solve_leaf"):
            inputs = _numeric_inputs(raw_inputs)
            solver = solve_leaf if name == "solve_leaf" else solve_c3_ball_berry
            actual = solver(LeafInputs(**inputs), **options)
            if not np.all(np.asarray(actual.converged)):
                failures.append(f"case {index} ({name}): intracellular CO2 solve did not converge")
        elif name == "leaf_biophysical_rates":
            inputs = _numeric_inputs({key: val for key, val in raw_inputs.items() if key != "params"})
            inputs["params"] = rates.RateParameters(**_numeric_inputs(raw_inputs["params"]))
            actual = rates.leaf_biophysical_rates(**inputs, **options)
        else:
            actual = FUNCTIONS[name](**_numeric_inputs(raw_inputs), **options)

        if hasattr(actual, "_fields"):
            if not isinstance(case["expected"], dict):
                raise ValueError(f"case {index}: structured expected outputs must be a mapping")
            actual_parts = [getattr(actual, key) for key in case["expected"]]
            expected_parts = list(case["expected"].values())
        else:
            actual_parts = actual if isinstance(actual, tuple) else (actual,)
            expected = case["expected"]
            expected_parts = expected if isinstance(actual, tuple) else (expected,)
        if len(actual_parts) != len(expected_parts):
            failures.append(f"case {index} ({name}): wrong number of expected outputs")
            continue
        for part, (observed, target) in enumerate(zip(actual_parts, expected_parts)):
            observed_np = np.asarray(observed)
            target_np = np.asarray(target)
            if observed_np.shape != target_np.shape:
                failures.append(
                    f"case {index} ({name}), output {part}: shape {observed_np.shape} != {target_np.shape}"
                )
                continue
            if not np.allclose(
                observed_np,
                target_np,
                rtol=case.get("rtol", 1e-10),
                atol=case.get("atol", 1e-12),
                equal_nan=False,
            ):
                worst = float(np.max(np.abs(observed_np - target_np)))
                failures.append(f"case {index} ({name}), output {part}: max absolute error {worst:g}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="JSON file of Fortran reference cases")
    args = parser.parse_args()
    failures = compare_fixture(args.fixture)
    if failures:
        for failure in failures:
            print(failure)
        return 1
    print("All reference cases matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
