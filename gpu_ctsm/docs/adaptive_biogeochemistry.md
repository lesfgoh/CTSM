# Deferred adaptive source records

The selected non-aquifer schedule advances an adaptive physical prefix, then
drains once over the full source duration. Physical trials do not advance
soil/gas history or the host clock.

`evolving_interval_step` separates accepted rates integrated with dt from a
fixed-shape `endpoint` selected from the last accepted recomputation. Rejected
diagnostic trials cannot replace or differentiate that boundary. Templates
define shapes/dtypes, not an initially valid boundary. Failed or exhausted
intervals expose only uncommittable prefix results.

`deferred_non_aquifer_proposal` wraps a real deferred land output, holds the
initial table metadata across physical substeps, retains actual pre-topology
diagnosis separately, and integrates surface/all-runoff rates alongside
optional vegetation/snow/SW rates. The callback must provide actual forcing,
water losses, evolving geometry and vegetation memory, with no BGC or clock
updates during the physical prefix.

`finish_deferred_non_aquifer_record` restores record-mean surface runoff,
executes perched/lateral drainage once, and independently checks whole-record
water/energy budgets. The finished interval carries a completed endpoint so
duplicate completion is rejected. The original accepted prefix remains a
separate diagnostic. A valid source receipt allows multiple physical steps
through atomic clock/carbon/soil/gas selection; unmarked multi-step packets
remain invalid. Soil/gas sources are applied once for the whole source record.

Real implicit-land tests include rejected long trials, two accepted 900-second
steps and one 1800-second drainage stage. They verify budgets, source duration,
atomic BGC acceptance, exhaustion, duplicate rejection and AD against finite
differences. A separate controller test includes rejected NaN endpoints and
checks they do not enter reverse AD. Clock/carbon/SW packets are controlled
inputs here, not a complete environmental-day producer.

On 2026-11-10, 19 endpoint/controller/record/acceptance tests passed in 41.45
seconds. After adding the completed-endpoint duplicate guard, the final three
record tests passed in 27.13 seconds. These overlapping focused checks do not
establish historical replay or full-suite status.

Next complete environmental-day wiring and midnight allocation/phenology/litter
under one daily checkpoint; the example callback integration below is implemented.
Aquifer-mode adaptive drainage, general bedrock mapping, source heat-order
parity, full initialization, replay and long-run AD/performance remain open.
Adaptive gradients are conditional on the selected time grid, not exact
event-time derivatives or evidence of coarse-step source solver parity.

The evolving vegetation example now accepts explicit non-aquifer/perched
parameters in `integrate` / `integrate_with_clock`. It defers drainage through
real canopy/soil/snow substeps, integrates actual cohort carbon plus source
snow/refreezing and both shortwave journals, finishes drainage once, restores
the original vegetation-rate structure, then prepares source optics and the
clock at record end. `source_fractional_land_step` exposes
`defer_record_drainage` so its topology transfers can complete without an
early withdrawal. Source diagnostics remain held in the accepted endpoint.

This is an example with synthetic forcing/parameters, not the historical site
producer. Full environmental-day integration, midnight phenology/allocation/
litter and the actual held soil/gas plant boundaries (including root
respiration/NPP histories) still need wiring. The new integration test uses
the computed clock, carbon and optics packet rather than controlled receipts;
soil/gas parameter and plant-boundary templates remain explicit test inputs.
Helper imports are performed before tracing so module-global JAX constants
cannot be created as leaked tracers during a first combined physics/BGC run.
On 2026-11-10, **three resolved-snow vegetation/optics/drainage/BGC integration
tests passed in 56.90 seconds** in a fresh process. They include invalid cached
optics rollback and full checkpoint restoration after a failed gas proposal.
Ten adjacent endpoint/deferred-record/non-aquifer water tests passed in 33.70
seconds. These focused checks do not constitute a current full-suite result.
The later [source-order audit](source_record_order.md) distinguishes the pinned
first-step daily gate from prototype midnight grouping. The actual current
carbon accumulation is in CanopyFluxes BEFORE dynamics; the late UpdateAccVars
is fire-only. The new source carbon-phase kernel preserves that order and
explicit cold partial windows; full environmental host wiring is still needed.
