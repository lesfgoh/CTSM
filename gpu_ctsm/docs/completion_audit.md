> Historical audit. The [current plan](implementation_plan.md#laptop-milestones-and-cluster-launch-gates)
> assigns bounded validation to the MacBook and accelerator scaling and
> long runs to the cluster after laptop acceptance. The hardware check
> below describes the earlier stop. Current results and open scientific
> requirements are tracked in the implementation plan.

# Previous completion audit (superseded)

The task stopped under the user's explicit instruction to raise an unresolvable
roadblock and end the task. **The implementation plan is not complete.**
No remaining feature is reclassified as finished by this audit.

## Verified external roadblock

Plan section 7 requires synchronized forward/backward measurements on NVIDIA
hardware, followed by GPU scaling and long-trajectory memory validation.
An actual check of the current execution environment returned:

```json
{
  "platform": "Darwin",
  "architecture": "arm64",
  "jax": "0.12.0.1",
  "jaxlib": "0.12.0.1",
  "default_backend": "cpu",
  "devices": ["cpu:0"],
  "nvidia_smi": null,
  "gpu_backend_error": "Unknown backend: 'gpu' requested, but no platforms that are instances of gpu are present. Platforms present are: cpu"
}
```

This was obtained by importing JAX in `gpu_ctsm/.venv`, checking
`jax.default_backend()`, `jax.devices()`, `jax.devices('gpu')`, and locating
`nvidia-smi`. Available tool metadata exposed no remote GPU execution tool.
The inspected project configuration supplied no GPU execution target.

CPU runs cannot supply NVIDIA performance, GPU memory or GPU numerical
validation evidence. Installing another Python package cannot give this
Darwin/ARM execution environment an NVIDIA device. An accessible external
NVIDIA/CUDA environment is required; none is connected to this task.
This is unresolvable with the execution resources currently provided.

## Plan audit against the current checkout

| Requirement | Evidence inspected | Disposition |
| --- | --- | --- |
| Leaf physics | `biogeophys/leaf.py`, `photosynthesis.py`, `rates.py`, reference/test infrastructure | Baseline exists; this audit does not certify all source regimes |
| Prescribed canopy | `driver/prescribed_canopy.py` and canopy/profile kernels | Fixed-structure baseline exists |
| Radiation, atmosphere and energy | Radiation package and canopy/surface/land drivers | Coupled baseline exists; documented host-fidelity omissions remain |
| Soil and water coupling | `driver/water_cycle.py`, `driver/non_aquifer_drainage.py`, `biogeophys/soil_water.py` and the Panama restart regressions | Tropical coupling exercised with water and energy gates. Full seasonal validation remains pending. Snow work is deferred. |
| Carbon pools and vegetation dynamics | `biogeochem` and `demography` packages, `test_tropical_source_record.py`, and Panama replay with native treefall | Coupled daily updates and carbon and nitrogen budgets exercised on CPU. Long-run source parity and history comparison remain pending. |
| Cold start, nine-cycle spin-up and evaluation | `examples/panama_replay.py`, archive restart evidence in the [implementation plan](implementation_plan.md) | The cold-start CLI ran against the full forcing archive and advanced beyond January. The full nine-cycle checkpoint, evaluation cycle and ensemble comparison remain pending. |
| Long-run gradients and NVIDIA scaling | `benchmark.py` measures leaf calls; local runtime exposes CPU only | Incomplete and externally blocked for required NVIDIA execution |

Source presence, passing component tests and synthetic short trajectories do
not prove completion of a full CTSM–FATES simulation or its 126-year spin-up.
The test suite was not rerun for this documentation-only audit; previous
reported test results are not presented as new completion evidence.

The unfinished model ports are engineering work, not declared unresolvable
roadblocks. Missing original restarts are also not used as a blocker: the plan
already requires explicit cold-start reconstruction from the pinned source.

## Resumption requirements

An accessible NVIDIA/CUDA machine, container host or remote job target would
remove the verified execution-resource roadblock. It would not complete the
remaining code or historical evaluation. Resume from the unfinished work in
[the implementation plan](implementation_plan.md#next-concrete-work-package),
and verify each full-model requirement before claiming plan completion.
