"""Synchronized CPU/GPU benchmark for the deterministic snow-free coupled example.

Reuses examples/vegetated_land.py: its synthetic warm 48-record forcing with
zero precipitation, the two-cohort initial state, and the staged vegetation /
land / carbon trajectory.  The benchmark compiles the trajectory once, times
synchronized forward and ``jax.value_and_grad`` calls, validates that forward
substeps were accepted and that the gradient is finite, and reports JAX device
identity plus every memory metric the backend exposes.  Metrics the backend
does not expose are recorded as unavailable, never inferred.

Commands (run from the repository root; ``PYTHONPATH=src`` is required so this
isolated copy, rather than an installed copy, supplies ``gpu_ctsm``)::

    PYTHONPATH=src python examples/benchmark_coupled.py --help
    PYTHONPATH=src python examples/benchmark_coupled.py                 # one-day CPU smoke
    PYTHONPATH=src python examples/benchmark_coupled.py --days 30       # longer horizon
    PYTHONPATH=src python examples/benchmark_coupled.py --days 1 --repeats 1 --no-gradient

Timings describe this component example only; they are not a CTSM speedup
claim.  The case is fixed-topology, snow-free, rain-free, and uses synthetic
forcing.  It is not a full FATES demography or cold-start benchmark.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

_EXAMPLES_DIR = Path(__file__).resolve().parent
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

# Public example setup: deterministic forcing, initial state and trajectory.
import vegetated_land as coupled

_RECORD_SECONDS = 1800.0

# Allocator counters commonly exposed by JAX GPU/TPU backends.  CPU returns
# None from Device.memory_stats(), so these keys are marked unavailable.
_DEVICE_MEMORY_KEYS = (
    "bytes_in_use",
    "peak_bytes_in_use",
    "bytes_limit",
    "peak_bytes_limit",
    "bytes_reserved",
    "peak_bytes_reserved",
    "bytes_available",
    "num_allocs",
    "largest_alloc_size",
)

# XLA executable memory fields in current JAX.  Missing fields are reported as
# unavailable so older/other backends remain explicit rather than silent.
_COMPILED_MEMORY_FIELDS = (
    "generated_code_size_in_bytes",
    "host_generated_code_size_in_bytes",
    "argument_size_in_bytes",
    "host_argument_size_in_bytes",
    "output_size_in_bytes",
    "host_output_size_in_bytes",
    "alias_size_in_bytes",
    "host_alias_size_in_bytes",
    "temp_size_in_bytes",
    "host_temp_size_in_bytes",
)

_LIMITATIONS = (
    "This measures the synthetic public example, not a production CTSM/FATES "
    "configuration; it is not a speedup claim.",
    "The case is fixed two-cohort, staged allocation, snow-free and rain-free; "
    "it has no demography, cold start, or SNICAR snow optics.",
    "Timing uses perf_counter and jax.block_until_ready, and includes Python/JAX "
    "dispatch overhead.",
    "compile_s times lower(...).compile(); first_call_s additionally captures "
    "lazy runtime initialization.",
    "Gradient timing is jax.value_and_grad, i.e. a forward plus reverse pass; "
    "only finiteness is validated, no finite-difference comparison is run.",
    "Device allocator counters are reported only when Device.memory_stats() "
    "exposes them; the CPU backend normally returns None.",
    "Compiled.memory_analysis() reports XLA executable/argument/temp sizes, not "
    "total device or process resident memory.",
    "Host RSS is process-wide and includes Python, JAX, and non-JAX allocations.",
    "Backend selection is external (for example JAX_PLATFORMS=cpu or cuda); the "
    "report records only the backend JAX actually used.",
)


def _plain(value: Any) -> Any:
    """Convert numpy/JAX scalars to JSON-friendly Python scalars."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _describe_device(device: Any) -> dict[str, Any]:
    return {
        "repr": repr(device),
        "platform": getattr(device, "platform", None),
        "device_kind": getattr(device, "device_kind", None),
        "id": _plain(getattr(device, "id", None)),
        "process_index": _plain(getattr(device, "process_index", None)),
        "host_id": _plain(getattr(device, "host_id", None)),
        "local_hardware_id": _plain(getattr(device, "local_hardware_id", None)),
    }


def _device_identity() -> dict[str, Any]:
    devices = jax.local_devices()
    try:
        x64_enabled = bool(jax.config.read("jax_enable_x64"))
    except Exception:  # pragma: no cover - config API is stable in supported JAX
        x64_enabled = None
    return {
        "jax_version": jax.__version__,
        "default_backend": jax.default_backend(),
        "local_device_count": len(devices),
        "x64_enabled": x64_enabled,
        "python_version": platform.python_version(),
        "host_platform": platform.platform(),
        "devices": [_describe_device(device) for device in devices],
    }


def _sample_stats(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    count = len(ordered)
    middle = count // 2
    median = (ordered[middle] if count % 2
              else 0.5 * (ordered[middle - 1] + ordered[middle]))
    return {
        "samples_s": [float(value) for value in samples],
        "count": count,
        "min_s": float(ordered[0]),
        "median_s": float(median),
        "mean_s": float(sum(ordered) / count),
        "max_s": float(ordered[-1]),
    }


def _run_once(compiled: Any, argument: Any) -> tuple[Any, float]:
    start = perf_counter()
    output = compiled(argument)
    jax.block_until_ready(output)
    return output, perf_counter() - start


def _measure_program(
    jitted: Any, argument: Any, *, warmup: int, repeats: int
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile once, validate/warm on the first call, then time synchronized calls."""
    start = perf_counter()
    compiled = jitted.lower(argument).compile()
    compile_s = perf_counter() - start

    first_output, first_call_s = _run_once(compiled, argument)
    for _ in range(warmup):
        _run_once(compiled, argument)

    samples: list[float] = []
    for _ in range(repeats):
        _, elapsed = _run_once(compiled, argument)
        samples.append(elapsed)

    timing = {
        "synchronized": True,
        "compile_s": float(compile_s),
        "first_call_s": float(first_call_s),
        "warmup_calls_after_first": int(warmup),
        **_sample_stats(samples),
    }
    return compiled, first_output, timing


def _validate_forward(output: Any) -> dict[str, Any]:
    """Check per-day acceptance/validity and confirm the case stayed snow-free."""
    (land, _), audit = output
    accepted = np.asarray(jax.device_get(audit.accepted)).astype(np.int64, copy=False)
    valid = np.asarray(jax.device_get(audit.valid), dtype=bool)
    water = np.asarray(jax.device_get(audit.water_residual), dtype=np.float64)
    energy = np.asarray(jax.device_get(audit.energy_residual), dtype=np.float64)
    accepted_flat = accepted.reshape(-1)
    valid_flat = valid.reshape(-1)
    all_valid = bool(np.all(valid_flat))
    all_accepted = bool(np.all(accepted_flat > 0))
    final_snow = float(jnp.max(jnp.abs(land.land.snow.water)))
    final_snow_depth = float(jnp.max(jnp.abs(land.cover.depth)))
    return {
        "days_valid": [bool(value) for value in valid_flat],
        "accepted_steps_per_day": [int(value) for value in accepted_flat],
        "accepted_steps_total": int(accepted_flat.sum()),
        "all_days_valid": all_valid,
        "all_days_have_accepted_steps": all_accepted,
        "max_water_residual_mm": float(np.max(np.abs(water))),
        "max_energy_residual_w_m2": float(np.max(np.abs(energy))),
        "final_snow_water_mm": final_snow,
        "final_snow_depth_m": final_snow_depth,
        "snow_free_throughout": final_snow == 0.0 and final_snow_depth == 0.0,
        "valid": all_valid and all_accepted,
    }


def _validate_gradient(output: Any) -> dict[str, Any]:
    value, gradient = output
    value_array = np.asarray(jax.device_get(value))
    gradient_array = np.asarray(jax.device_get(gradient))
    response_finite = bool(np.all(np.isfinite(value_array)))
    gradient_finite = bool(np.all(np.isfinite(gradient_array)))
    return {
        "response_finite": response_finite,
        "response_value": float(value_array),
        "gradient_finite": gradient_finite,
        "gradient_value": float(gradient_array),
        "gradient_nonzero": bool(np.any(gradient_array != 0.0)),
        "valid": response_finite and gradient_finite,
    }


def _device_memory(device: Any) -> dict[str, Any]:
    """Report allocator counters only when the backend actually exposes them."""
    try:
        stats = device.memory_stats()
    except Exception as exc:  # pragma: no cover - backend dependent
        return {
            "available": False,
            "source": "Device.memory_stats()",
            "reason": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            "unavailable": list(_DEVICE_MEMORY_KEYS),
        }
    if stats is None:
        return {
            "available": False,
            "source": "Device.memory_stats()",
            "reason": "backend returned None (no allocator counters exposed)",
            "metrics": {},
            "unavailable": list(_DEVICE_MEMORY_KEYS),
        }
    metrics = {key: _plain(stats.get(key)) for key in _DEVICE_MEMORY_KEYS}
    unavailable = [key for key, value in metrics.items() if value is None]
    other = {
        key: _plain(value)
        for key, value in stats.items()
        if key not in _DEVICE_MEMORY_KEYS
    }
    return {
        "available": True,
        "source": "Device.memory_stats()",
        "unit": "bytes for *_bytes/*_size counters",
        "metrics": metrics,
        "other": other,
        "unavailable": unavailable,
    }


def _compiled_memory(compiled: Any) -> dict[str, Any]:
    """Report XLA executable memory analysis, or mark it unavailable."""
    try:
        analysis = compiled.memory_analysis()
    except Exception as exc:  # pragma: no cover - backend dependent
        return {
            "available": False,
            "source": "Compiled.memory_analysis()",
            "reason": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            "unavailable": list(_COMPILED_MEMORY_FIELDS),
        }
    if analysis is None:
        return {
            "available": False,
            "source": "Compiled.memory_analysis()",
            "reason": "backend returned None",
            "metrics": {},
            "unavailable": list(_COMPILED_MEMORY_FIELDS),
        }
    values: dict[str, Any] = {}
    for name in dir(analysis):
        if name.startswith("_"):
            continue
        value = getattr(analysis, name)
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            values[name] = _plain(value)
    metrics = {name: values.get(name) for name in _COMPILED_MEMORY_FIELDS}
    unavailable = [name for name, value in metrics.items() if value is None]
    other = {name: value for name, value in values.items() if name not in metrics}
    return {
        "available": True,
        "source": "Compiled.memory_analysis()",
        "metrics": metrics,
        "other": other,
        "unavailable": unavailable,
        "note": "XLA executable/argument/temp sizes, not total resident memory.",
    }


def _host_memory() -> dict[str, Any]:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        raw_value = int(usage.ru_maxrss)
        raw_units = "bytes" if sys.platform == "darwin" else "kibibytes"
        scale = 1 if raw_units == "bytes" else 1024
        return {
            "available": True,
            "source": "resource.getrusage(RUSAGE_SELF).ru_maxrss",
            "max_rss_bytes": raw_value * scale,
            "raw_value": raw_value,
            "raw_units": raw_units,
            "note": "Peak resident set size of the Python process, including non-JAX memory.",
        }
    except Exception as exc:  # pragma: no cover - resource is Unix-only
        return {
            "available": False,
            "source": "resource.getrusage(RUSAGE_SELF)",
            "reason": f"{type(exc).__name__}: {exc}",
        }


def _live_arrays() -> dict[str, Any]:
    try:
        arrays = jax.live_arrays()
        return {
            "available": True,
            "source": "jax.live_arrays()",
            "count": len(arrays),
            "payload_bytes": int(
                sum(int(getattr(array, "nbytes", 0)) for array in arrays)
            ),
            "note": "Payload only; shared or aliased buffers may be counted more than once.",
        }
    except Exception as exc:  # pragma: no cover - backend dependent
        return {
            "available": False,
            "source": "jax.live_arrays()",
            "reason": f"{type(exc).__name__}: {exc}",
        }


def _memory_unavailable(memory: dict[str, Any]) -> list[str]:
    entries: list[str] = []
    labels = (
        "device_allocator_after_forward",
        "device_allocator_after_gradient",
        "compiled_forward",
        "compiled_gradient",
        "host_process",
        "live_arrays_after_runs",
    )
    for label in labels:
        block = memory.get(label)
        if not isinstance(block, dict) or block.get("skipped"):
            continue
        if not block.get("available", False):
            entries.append(f"{label}: {block.get('reason', 'unavailable')}")
            continue
        for key in block.get("unavailable", []):
            entries.append(
                f"{label}.{key}: not reported by {block.get('source', 'backend')}"
            )
    return entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--days", type=int, default=1,
        help="simulated days in the coupled horizon (default: 1)",
    )
    parser.add_argument(
        "--repeats", type=int, default=2,
        help="timed synchronized calls per compiled program (default: 2)",
    )
    parser.add_argument(
        "--warmup", type=int, default=0,
        help="extra untimed calls after the validated first call (default: 0)",
    )
    parser.add_argument(
        "--vcmax", type=float, default=50.0,
        help="top-canopy Vcmax25, the scalar differentiated variable (default: 50)",
    )
    parser.add_argument(
        "--two-strata", action="store_true",
        help="place the smaller cohort below the larger cohort (default: off)",
    )
    parser.add_argument(
        "--no-gradient", action="store_true",
        help="skip value_and_grad compilation and timing (default: off)",
    )
    return parser


def validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    if args.days < 1:
        parser.error("--days must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if not np.isfinite(args.vcmax):
        parser.error("--vcmax must be finite")
    return args


def measure(
    *,
    days: int,
    repeats: int,
    warmup: int,
    vcmax: float,
    two_strata: bool,
    gradient: bool,
) -> dict[str, Any]:
    """Run the coupled benchmark and return a JSON-serializable report."""
    forcing = coupled.records()
    records_per_day = int(forcing.precipitation.shape[0])
    initial_snow = float(jnp.max(jnp.abs(coupled.LAND.land.snow.water)))
    initial_snow_depth = float(jnp.max(jnp.abs(coupled.LAND.cover.depth)))
    max_precipitation = float(jnp.max(jnp.abs(forcing.precipitation)))
    snow_free = (
        max_precipitation == 0.0
        and initial_snow == 0.0
        and initial_snow_depth == 0.0
    )
    if not snow_free:
        raise RuntimeError(
            "examples/vegetated_land.py is no longer the expected deterministic "
            "snow-free case; refusing to label this run snow-free"
        )

    cohort_stratum = jnp.array([1, 0]) if two_strata else None
    strata = 2 if two_strata else 1

    def forward(vcmax_value: Any) -> Any:
        return coupled.trajectory(
            vcmax_value,
            days=days,
            cohort_stratum=cohort_stratum,
            strata=strata,
        )

    def response(vcmax_value: Any) -> Any:
        (_, plants), _ = coupled.trajectory(
            vcmax_value,
            days=days,
            cohort_stratum=cohort_stratum,
            strata=strata,
        )
        return jnp.sum(coupled.DENSITY * plants.carbon.leaf.sum(axis=-1))

    argument = jnp.asarray(vcmax, dtype=jnp.float64)
    device = jax.local_devices()[0]

    forward_compiled, forward_output, forward_timing = _measure_program(
        jax.jit(forward), argument, warmup=warmup, repeats=repeats
    )
    forward_validation = _validate_forward(forward_output)
    after_forward = _device_memory(device)

    gradient_compiled = None
    if gradient:
        gradient_compiled, gradient_output, gradient_timing = _measure_program(
            jax.jit(jax.value_and_grad(response)),
            argument,
            warmup=warmup,
            repeats=repeats,
        )
        gradient_timing["quantity"] = "value_and_grad (forward + reverse pass)"
        gradient_validation = _validate_gradient(gradient_output)
        after_gradient = _device_memory(device)
    else:
        gradient_timing = {
            "skipped": True,
            "reason": "disabled by --no-gradient",
            "synchronized": True,
        }
        gradient_validation = {
            "skipped": True,
            "reason": "disabled by --no-gradient",
            "gradient_finite": None,
            "valid": None,
        }
        after_gradient = {
            "available": False,
            "skipped": True,
            "reason": "disabled by --no-gradient",
        }

    compiled_forward_memory = _compiled_memory(forward_compiled)
    compiled_gradient_memory = (
        _compiled_memory(gradient_compiled)
        if gradient_compiled is not None
        else {
            "available": False,
            "skipped": True,
            "reason": "disabled by --no-gradient",
        }
    )

    memory = {
        "device_allocator_after_forward": after_forward,
        "device_allocator_after_gradient": after_gradient,
        "compiled_forward": compiled_forward_memory,
        "compiled_gradient": compiled_gradient_memory,
        "host_process": _host_memory(),
        "live_arrays_after_runs": _live_arrays(),
    }
    memory["unavailable"] = _memory_unavailable(memory)
    memory["notes"] = [
        "Device allocator and live-array samples include outputs retained from "
        "preceding phases.",
        "Skipped gradient blocks are marked skipped, not unavailable.",
    ]

    validation_valid = bool(
        forward_validation["valid"]
        and (gradient_validation["valid"] if gradient else True)
    )
    timing: dict[str, Any] = {
        "forward": forward_timing,
        "gradient": gradient_timing,
        "total_compile_s": float(
            forward_timing["compile_s"]
            + (gradient_timing.get("compile_s", 0.0) if gradient else 0.0)
        ),
    }

    pft_count = (
        int(np.size(coupled.PFT_IDS)) if hasattr(coupled, "PFT_IDS") else None
    )
    return {
        "benchmark": "coupled_ctsm_fates",
        "status": "ok" if validation_valid else "failed",
        "case": {
            "description": (
                "deterministic synthetic warm, snow-free coupled "
                "vegetation/land trajectory"
            ),
            "source": "examples/vegetated_land.py",
            "forcing": (
                "vegetated_land.records(): 48 half-hour records/day, "
                "zero precipitation"
            ),
            "initial_state": "vegetated_land.LAND and vegetated_land.PLANTS",
            "snow_free": snow_free,
            "initial_snow_water_mm": initial_snow,
            "initial_snow_depth_m": initial_snow_depth,
            "max_precipitation_mm_per_record": max_precipitation,
            "cohort_count": int(np.size(coupled.DENSITY)),
            "pft_count": pft_count,
        },
        "device": _device_identity(),
        "horizon": {
            "days": int(days),
            "records_per_day": records_per_day,
            "record_seconds": _RECORD_SECONDS,
            "simulated_seconds": float(days * records_per_day * _RECORD_SECONDS),
            "strata": int(strata),
            "two_strata": bool(two_strata),
        },
        "settings": {
            "repeats": int(repeats),
            "warmup": int(warmup),
            "vcmax25top": float(vcmax),
            "argument_dtype": str(argument.dtype),
            "gradient_enabled": bool(gradient),
        },
        "validation": {
            "forward": forward_validation,
            "gradient": gradient_validation,
            "valid": validation_valid,
        },
        "timing": timing,
        "memory": memory,
        "limitations": list(_LIMITATIONS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = validate_args(parser, parser.parse_args(argv))
    report = measure(
        days=args.days,
        repeats=args.repeats,
        warmup=args.warmup,
        vcmax=args.vcmax,
        two_strata=args.two_strata,
        gradient=not args.no_gradient,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["validation"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
