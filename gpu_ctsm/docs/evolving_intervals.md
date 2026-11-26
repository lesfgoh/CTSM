# Evolving land intervals and transition refinement

`driver.evolving_interval.evolving_interval_step` wraps a pure coupled land
advance in a bounded sequence of substeps. Each accepted substep re-diagnoses
cover and carries the updated physical stores, drainage history and snow
representation into the next substep. Weather/radiation preparation remains
an explicit callback responsibility.

The controller detects snow appearance/melt-out, resolved/unresolved changes,
pond appearance/disappearance and zero/nonzero snow flux area. A proposal
crossing one of those boundaries is retried with a shorter interval until
its bracket is no longer than `minimum_timestep`. Ordinary valid intervals
can stay long. This is finite-resolution event localization, not an exact
event-time root or original-host iteration/operation parity.

## Callback and storage contracts

The callback signature is `advance(state, elapsed, dt) -> IntervalProposal`.
Use `interval_proposal(output, forcing)` to adapt an `evolving_land_step`
result and its actual `LandForcing`. The adapter retains external rain/snow
and signed ET/runoff/baseflow rates, together with the modeled incoming and
outgoing energy rates. Dew is negative water loss. Do not multiply rates by
`dt` in the adapter; the controller integrates them once.

`energy_storage(state)` must return complete modeled land enthalpy in J/m2
using the same grid, hydrologic prefix, porosity, thermal parameters and
bedrock configuration as the advance. Water storage is calculated directly
from the physical land state. Both individual proposals and the entire
outer interval have independent water and energy ledgers. Invalid flags,
unmet demand and inconsistent ledgers cannot be accepted by refinement alone.

All callbacks must be pure JAX calculations, with fixed state topology and
consistent precision. Read NetCDF and prepare host data outside compilation.
The callback receives the actual elapsed time and subinterval duration, so
it can use a chosen time-varying forcing/radiation policy. The controller
does not invent an interpolation rule or silently hold weather constant.

Batch axes precede physical layers. Optional scalar cover/history metadata
are broadcast to those batch axes before the loop. All batch members share
one time grid: any member's event or invalid proposal refines the whole
batch. This keeps vectorized physical advances and prevents accepting a bad
member; grouping members by regime may improve throughput later.

## Bounds, traces and transaction rules

`maximum_timestep` optionally limits ordinary substeps. `minimum_timestep`
sets the refinement floor (default 1 second); `max_attempts` is a positive
static capacity (default 64). `mass_tolerance`, default 1e-8 mm, controls
presence classification only and never removes water from physical stores.

`trace` records used attempts, elapsed time, duration, acceptance, proposal
validity and per-column event bits. Rejected trials change neither stores
nor integrated fluxes. Accepted durations sum exactly to the requested
interval when `completed` is true. Initial/final physical storage and the
integrated external fluxes determine the reported residuals.

An invalid proposal at the floor sets `failed`; running out of attempts
sets `exhausted`. Both invalidate the entire interval. The returned accepted
prefix and elapsed time are diagnostic in that case: callers must not commit
partial stores as a successful outer interval. No unconverged proposal,
orphan energy or unserved demand is hidden by a minimum-step acceptance.

| Event bit | Meaning |
| --- | --- |
| 1 / 2 | Snow appears / disappears |
| 4 / 8 | Snow resolves / collapses |
| 16 / 32 | Pond appears / disappears |
| 64 / 128 | Snow flux area becomes positive / zero while snow remains |

These flags do not detect every possible interior area threshold. In
particular, full-cover overlap boundaries, internal neighboring-layer events
and radiative aging require further work.

## Differentiation and phase precision

A detached diagnostic trial determines acceptance. Only accepted physics is
recomputed on the differentiable path; even a rejected NaN proposal cannot
contaminate its gradient. `rematerialize=True` checkpoints accepted advances
for reverse AD. The straightforward implementation evaluates valid accepted
physics twice in forward execution, a documented cost to measure/optimize.

Gradients are conditional on the chosen adaptive time grid and active
branches. Discrete controller decisions and implicit event-time derivatives
are not differentiated. Tests check analytic and finite-difference gradients
through melt and rejection; these do not establish general derivatives of
parameter-dependent event timing or the 126-year spin-up.

Short thaw substeps exposed roundoff in the CH phase inverse: near its
liquidus, a temperature ULP can imply enough latent mass to fail the energy
check. `decode_enthalpy` now inverts CH equilibrium in liquid fraction,
recovering temperature from the analytic inverse retention/Clapeyron
relation. It preserves the equation and existing tolerances. All-liquid
subfreezing and empty-soil states use their linear heat capacity. This
improves latent-energy precision without loosening conservation checks.

## Example and validation scope

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/unresolved_snow.py --collapse --substeps
```

The 16-record FATES example holds weather/radiation over each supplied
half-hour record and uses 30-second transition resolution. It completed
collapse, persistence and full thaw with 34 accepted substeps and 21 rejected
trials. Final snow and integrated snow history were zero. Maximum outer
residuals were 8.858191957727968e-13 mm water and
7.818777764138455e-7 W/m2 energy. These are conservation results, not a
convergence study or historical replay.

Controller tests include exact analytic melt budgets/brackets, shared batch
grids, time-varying callback clocks, rejected/failed/exhausted transactions,
independent rejection of falsely valid proposals, rejected-NaN gradient
isolation and conditional finite-difference gradients. Coupled tests use
both bulk and padded snow stores. Near-liquidus phase tests verify latent
energy, gradients and all-liquid/empty limits. The full JAX CPU FP64 regression run passed all 314 tests in 996.57 seconds
on 2026-11-07, including the new controller, bulk/padded coupled intervals and
near-liquidus phase regressions. This test duration includes compilation and
is not a model throughput benchmark.

Optional `rates` PyTrees and `rate_template` now integrate additional selected
fluxes over accepted substeps. `integrated_rates` contains their time integrals;
invalid/nonfinite rates reject a proposal, and rejected trials add nothing.
The carbon adapter uses this for cohort GPP, maintenance and nitrogen fixation.
See [carbon_accounting.md](carbon_accounting.md) for units, daily buffers and
validation. The last substep's GPP is not an interval mean.
