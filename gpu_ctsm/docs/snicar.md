# SNICAR port status

The pinned `SnowSnicarMod.F90` numerical core and grain aging are implemented
in JAX FP64. An optional evolving/adaptive backend now carries source snow
topology, accepted rates, record-boundary aging and atomic optical commits.
The historical vegetation/forcing example still needs to select that backend
and consume cached SNICAR layer forcing; source thermal-order equivalence,
aerosol hydrology and full historical replay remain incomplete.

## Implemented boundaries

- `radiation/snicar.py:adding_doubling` consumes mixed optical depth,
  single-scattering albedo and asymmetry by layer/band. It preserves the
  delta-Eddington transform, eight-angle Gaussian diffuse integration,
  transmission cutoff, exponential floor and source absorption/error rules.
  Both illumination streams are returned. Actual direct/diffuse Mie tables
  differ; `snow_radiation` selects each stream from its own solve.
- `io/snicar.py` reads five-band ice/aerosol properties and solar weights,
  with explicit solar-spectrum/dust choices, dimension/domain validation and
  optional SHA256 verification. Source hydrophilic/hydrophobic BC/OC table
  aliases are preserved. Arrays are NumPy FP64; device conversion belongs
  outside this host I/O boundary. Aging arrays are transposed into source
  density/gradient/temperature order.
- `radiation/snow_optics.py:mix_snow_optics` uses the host's integer-micron
  radius lookup, four snow shapes, external aerosol mixing, optional BC/dust
  internal mixing, and source band-4/5 aerosol suppression. Shape factors and
  aspect ratios may use the source recommended values or explicit values.
  Shape correction precedes internal-mixing SSA changes. Optical constants
  are generated from the pinned Fortran by `tools/generate_snicar_constants.py`.
- `radiation/snow_radiation.py:snow_radiation` combines the tables, optical
  preparation and separate illumination solves, VIS/NIR weighting and source
  high-SZA correction. Night/no-snow, strict minimum-SWE comparisons and a
  fictitious fresh-radius layer for unresolved snow are explicit branches.
  Outputs include broadband/spectral albedos and absorption by layer plus
  underlying soil. The fictitious layer remains separate, for the eventual
  source SurfaceRadiation layer-transition handling.
- `biogeophys/snow_grain.py:age_snow_grains` ports resolved-layer dry/wet
  growth, temperature-dependent fresh snow radius, refreezing mass fractions
  and limits. Column water masses use kg/m2; local snow thickness is multiplied
  by the flux snow fraction when computing gradients/density. Inputs use a
  contiguous active layer prefix, with NaN-safe unused padding. Unresolved
  snow uses the source minimum-radius rule separately. Parameters are explicit;
  test parameter values are not asserted to be reconstructed site defaults.

The source host calls grain aging after snow hydrology/filter reconstruction
and before end-of-record surface albedo. Driver integration must preserve that
ordering and commit grain memory only with accepted land records. Rounded
aging lookup indices use Fortran NINT (ties away from zero) and the source
223 K origin, despite the asset coordinate starting at 223.15 K. Derivatives
are conditional on those discrete table/structural branches.

## Evidence

`tools/generate_snicar_solver_fixture.py` extracts and compiles the unchanged
solver equations/constants. Nine cases cover thin/opaque, multi-layer,
low-sun and bright-ground conditions. `tools/generate_snow_grain_fixture.py`
compiles the unchanged resolved aging loop and fresh-radius branches against
the pinned aging asset; five cases cover dry/wet snow, snowfall/refreezing,
old-restart radius correction and upper-radius clipping. Fixtures record
source/asset hashes, compiler and harness boundaries.

`tools/generate_snow_optics_fixture.py` compiles the unchanged optical loops
with source constants and pinned tables for 19 cases: all four snow shapes,
both internal-mixing switches, direct/diffuse tables, radius endpoints and
custom shape/aspect choices. With `--radiative-transfer` it also compiles the
source delta transform, adding-doubling, broadband and SZA equations for 20
combined cases, including thin snow where the source SZA adjustment produces
negative top-layer NIR absorption. The default strict policy rejects that
output; explicit `validity_policy='source'` preserves it with
`physical_valid=False`. Neither policy clips or repairs the source values.

The solver, table-reader, grain, mixing and combined radiation tests together
passed **72 tests** on CPU FP64. These include JAX/Fortran comparisons, padding/batching, optical-property
and grain-radius AD/finite-difference checks, all supported spectrum/dust
selections, complete snow-mass-to-albedo AD, strict/source quality policies
and invalid-input checks. This does not establish full-model or
GPU equivalence. Asset-dependent tests skip when files have not been fetched;
they ran with both pinned files present for this result.

## Remaining SNICAR work

1. Wire cached layer forcing and the source-record path into the historical
   vegetation/forcing driver. Evolving/adaptive selection, accepted-rate
   integration and record transactions now exist. Resolve optical/flux-area
   consistency during evolving snow-cover and structural transitions.
2. Port or establish the required equivalence of the source lagged thermal
   order; the current implicit heat/CH-pore algorithm is a declared extension.
   Add atmospheric aerosol deposition and liquid scavenging to the structural
   aerosol-memory transfers already present.
3. Reconstruct selected cold-state snow/aerosol configuration and parameter
   provenance, then run coupled cold-transition/long-run validation. The
   five-band default asset is supported; the alternative 480-band option
   remains unsupported and must not be silently accepted.

Reference files are reconstructed pinned namelist-default assets, not the
unavailable original experiment configuration; see `fixtures/snicar_assets.json`.

## Snow-layer absorption and heat boundary

`radiation/snow_absorption.py:snow_layer_shortwave` implements the pinned
`SurfaceRadiationMod.F90` use of cached SNICAR factors with the **current**
layer count. Cached top-down prefixes are aligned to the source's fixed
bottom-indexed snow slots before summing current layers. It preserves the
source mismatch redistribution (one layer: 60% snow/40% soil; multiple layers:
75%/25% in the top two), shallow no-subgrid/lake override, pre-redistribution
subsurface diagnostic and post-redistribution penetrating-flux diagnostic.
Both fixed-index and current-prefix absorption arrays are returned.
`tools/generate_snow_absorption_fixture.py` compiles the unchanged source
branches for nine topology/subgrid/lake cases. Its 11 tests also check
batching, NaN cache padding, gradients and prefix validity.

`layered_snow_step(..., layer_heat=...)` accepts distributed nonadvective
heat in the prepared thermal layers. This heat is **included** in the supplied
net `surface_heat`: its sum is removed from the top boundary before the
per-layer contributions are added. Sending heat into an inactive thermal
layer invalidates the proposal. `covered_snow_step` converts column-area
layer fluxes to covered-area fluxes exactly once; `WaterCycleBoundary` carries
those optional fluxes as `snow_layer_heat`.

`fractional_land_step(..., snow_layer_absorption=...)` takes the redistributed
snow-plus-soil profile per snow-covered area, already averaged over the
vegetated/bare mosaic. It checks that the sum matches snow-tile absorbed SW,
multiplies by snow flux fraction once, sends the underlying-soil component to
soil heat, and distributes the remainder in snow. The existing whole-column
energy journal continues to count incident SW only once. Evolving-land callers
can forward this option through their existing land options.

This is an explicit geometry boundary: profiles must match the snow thermal
layers **after** the existing precipitation/remap preparation. Automatic
mapping of source snow split/merge events, grain/aerosol memory transfer and
end-of-record optical-clock installation remain open. The current snow kernel
uses its documented geometric split/merge method; these changes do not claim
that method matches the source topology algorithm. The clocked cold example
still uses prescribed snow spectra until that state/order integration exists.

The new absorption/heat/land checks passed **16 tests**: nine compiled-source
redistribution cases, padding/batching and gradient checks, distributed-heat
energy journals, covered-area conversion, a coupled fractional-land AD/finite-
difference check, and table-based SNICAR through the snow/soil heat boundary.
These validate the explicit profile boundary, not automatic long-run grain
state or evolving topology integration.

Verification after the heat-interface changes also passed **86** combined
SNICAR/absorption/layer-heat checks and **29** fractional-land, water-cycle,
unresolved-snow routing/exchange and phase/snow regressions. The two coupled
land tests above passed separately. The earlier full-suite baseline has not
been rerun for this increment.

## Source snow topology and optical stores

`biogeophys/snow_topology.py` introduces an explicit `SnowTopologyState` with
liquid/ice mass, temperature, column-area depth, grain radius, eight extensive
aerosol masses and a top-down active prefix. It is a JAX PyTree, with fixed
capacity, batch broadcasting and masked unused values.

`divide_snow_layers` ports the source `DivideSnowLayers` traversal. Thick
bottom layers split in half with copied radii and the source temperature-
gradient rule. Excess upper-layer depth transfers water/aerosols into the
next layer; `Combo` combines sensible/latent enthalpy at fixed phases, and
`MassWeightedSnowRadius` combines receiving radii with its source bounds.
The last capacity slot is never subdivided. Thresholds and lake offset are
explicit inputs, not claimed site defaults.

`combine_thin_snow_layers` ports the thin/dilute merge stage of
`CombineSnowLayers`: top layers merge downward, bottom layers upward, and
interior layers select their thinner neighbor, breaking equal-thickness ties
downward. The source scan order, `Combo`, raw mass-weighted radius (without
an additional clamp in this branch) and extensive aerosol sums are retained.
This stage expects the source low-ice elimination and pack-collapse stages
to have already run; it does not silently substitute for them.

`tools/generate_snow_division_fixture.py` compiles the original division loop,
`Combo` and bounded radius equations for ten cases (only repeated Fortran
construct labels are renamed by the harness).
`tools/generate_snow_combination_fixture.py` compiles the original thin-merge
loop and `Combo` for nine cases, using bulk-array pointer aliases and no water
tracers. Hashes/compiler and excluded boundaries are recorded in the fixtures.
Twenty-three topology checks pass: compiled-source comparisons, store/energy
conservation, padding/batching, conditional derivatives and a composed
merge → divide → grain aging → table-based SNICAR aerosol-to-albedo gradient.

An optional evolving/adaptive backend now installs these topology functions
and transfers. The historical vegetation/forcing example still uses its
legacy remapper until it selects this backend and validated layer forcing. In particular, source low-ice elimination deliberately retains
the receiving layer's temperature and radius, while ordinary thin-layer
merges adjust both. That distinction is preserved and diagnosed by the transfer stage.

The combined topology, absorption and SNICAR numerical regression selection
passed **106 tests** on CPU FP64 after this increment. No full-suite or
historical replay result is claimed by that selection.

## Low-ice removal, collapse and ordered topology update

`biogeophys/snow_removal.py:remove_snow_layers` implements the earlier stages
of `CombineSnowLayers`. Layers with ice <= 0.01 kg/m2 transfer water and depth
into the layer below; the receiving temperature and radius stay unchanged,
as in the source. Bottom-layer water goes to soil on soil/crop/urban landunits;
the source non-soil branch is returned as discarded water. Empty layers left
by complete melt are valid inputs to this removal stage.

A shallow/dilute ordinary-soil pack collapses when column depth is below the
first minimum thickness or bulk density is below 50 kg/m3. The lake branch
uses its own minimum-depth/offset rule. Collapsed ice/depth are returned for
an unresolved store; liquid goes to soil where applicable. Aerosols removed
from the active pack are returned as eight explicit loss receipts. Inactive
slots are zeroed in the JAX representation, corresponding to the subsequent
source inactive-layer cleanup.

Receipts include the parcels' original enthalpy. The internal snow-energy
change caused by retaining receiving temperature is reported separately and
is **not** forced to zero. Applying receipts to soil/unresolved stores at a
different temperature requires the host's explicit equilibration and energy
journal. This numerical-source diagnostic must not be confused with a zero
whole-land conservation residual or silently absorbed into precipitation.

`driver/snow_topology.py:update_snow_topology` orders removal/collapse,
thin-layer merging and division, carrying their diagnostics and checking the
combined water/aerosol/energy journal including all receipts and the source
internal-energy change. Parameters remain explicit. The original fractional kernel retains its legacy remapper for component
fixtures. The optional source fractional/evolving paths preserve thermal
identity, apply these receipts and carry grain/aerosol state; historical
forcing cutover and layer-forcing integration remain open.

`tools/generate_snow_removal_fixture.py` compiles the unchanged source removal
and collapse loops with bulk-array aliases for 13 cases, including zero-mass
layers, exact thresholds, soil/non-soil/lake branches, shallow/dilute collapse
and repeated removal. Sixteen focused checks verify source outputs, receipts,
source energy change, padding, batching, gradients and ordered topology.

After this increment, the combined removal/topology/absorption/SNICAR numerical
selection passed **122 tests** on CPU FP64. The full suite and historical
replay were not rerun by this selection.

## Applying topology receipts to thermal stores

`driver/snow_thermal_transfer.py:apply_snow_topology` consumes an ordinary-soil
post-hydrology `WaterCycleState` and its ordered topology proposal. It builds
resolved `SnowLayers`, adds soil receipt mass/enthalpy, and equilibrates soil
and collapsed ice with the existing joint CH phase/pore solve. Meltwater and
pore excess enter the explicit pond store with their enthalpy. Unresolved ice
uses the first snow slot and explicit unresolved classification, preserving
the existing storage contract. Grain/aerosol fields stay in the topology
proposal and must be committed with the thermal result.

Water and energy checks reject proposals computed from a different original
snow state. The energy journal retains `source_energy_change` separately;
conservative receiver equilibration does not hide or repair the source
low-ice receiving-temperature effect. This adapter is a conservative host
extension; it does not assert equivalence between CH inversion and the
Fortran's lagged thermal/phase update order. It is installed in the optional source fractional/evolving step; the
historical vegetation/forcing example has not yet selected that path.

Testing the dense, nearly saturated cold-soil transfer exposed latent-energy
precision loss in the old temperature-root implementation of
`decode_saturated_unresolved_snow`. It now solves for unfrozen pore-water
fraction and derives temperature, retaining the separate all-liquid cold
branch. This avoids recomputing liquid/ice from rounded temperature near the
liquidus. The heat tolerances were retained; the adapter's near-liquidus
regression requires closure within 1e-7 J/m2.

## Post-transfer grain and optical proposal

`state/snow_optics.py:SnowOpticalMemory` stores resolved grain radii, extensive
column aerosol masses and the unresolved-radius diagnostic.
`driver/snow_optics.py:prepare_snow_optics` composes ordered-topology and
thermal-transfer outputs with source inactive aerosol cleanup, grain aging,
Mie/RT preparation and soil/snow albedo blending. Flux and albedo snow
fractions remain separate inputs. Resolved source grain fields follow the
post-topology state; collapsed snow uses the retained unresolved store and
source minimum-radius RT branch.

Refreezing rates must be explicit on the final source layer grid, and ground
snowfall must already account for interception. This boundary does not infer
refreezing from net ice changes or replace missing forcing. Grain memory is
a candidate for every completed host record; ground/radiation are next-record
candidates for scheduled `doalb` updates. The caller must commit land, grain
and aerosol memory, and the held/updated optical snapshot atomically. The evolving/adaptive backend carries memory and accepted-rate integrals;
record helpers invoke this proposal and the optical transaction. The
historical vegetation/forcing example has not yet selected these helpers.
The thermal adapter retains its declared CH extension rather than claiming
source thermal-order equivalence.

Four focused checks pass for resolved, unresolved and snow-free proposals,
aerosol transfer accounting, refreezing effects and a gradient from extensive
aerosol mass through topology/thermal/grain/RT into next ground albedo.

Validation after thermal/proposal integration passed **137** combined
SNICAR/topology/transfer/proposal checks, **35** direct transfer/phase checks
and **28** broader unresolved-routing, collapse-gradient/routing and phase/
snow regressions. The direct selection overlaps the combined selection. An
additional analytical subfreezing-all-liquid soil/snow case checks the retained
linear cold branch and its heat-capacity derivative. No full-suite or
historical-driver replay is claimed.

## Atomic snow/ground/canopy optical records

`RadiationClock` now optionally carries a fixed-capacity SNICAR response and
its explicit initialization flag. `cold_radiation_clock(..., ground=...,
snow_capacity=...)` initializes source snow-history albedo .6 and source
absorption sentinels (`spval=1e36`). Those are uninitialized source factors,
not a physical RT result. The cold coefficient mask spans allocated slots
solely to preserve source fixed-bottom-index fallback behavior. Physical snow
activity is supplied separately to `snow_layer_shortwave`.

The first cold FATES-only solve (`doalb=False`) retains those SNICAR/ground
values. A normal `doalb=True` record checks SNICAR validity/quality and its
consistency with the ground snow albedos before installing any optical store.
Ground selection now happens after all validations, so SNICAR failure cannot
partially update ground albedo. Held initialized source-quality caches require
explicit `validity_policy='source'` when their physical flag is false.

`commit_snow_clocked_interval` commits the post-topology interval, every-record
`SnowOpticalMemory`, and scheduled canopy/ground/SNICAR optics together.
Invalid or incomplete intervals, invalid memory, optical mismatch and rejected
RT quality restore land, memory, all optical snapshots and counters. An
unscheduled RT candidate does not reject otherwise valid memory; the proposal
now exposes `memory_valid` separately from full optical validity. Adaptive
trials never invoke this commit. `cold_snow_optical_memory` supplies source
minimum radii for resolved layers or an explicit unresolved snow store, zero
radius for snow-free columns, and zero aerosol masses on an explicit initial
layer mask, without inventing initial snow mass. The branch distinction follows
`WaterDiagnosticBulkType.F90:InitBulkCold`; aerosol zeros follow `AerosolMod.F90`.

Focused transaction tests cover cold fallback sentinels, first special record,
hold/refresh, atomic failures and incomplete intervals, strict/source policies,
changing grain memory under held optics, and scheduled/held cache gradients.
The historical thermal timestep still needs to invoke the source topology
and proposal pipeline with its physical snow phase/refreezing diagnostics;
these transaction APIs do not by themselves establish a historical replay.

Clock/proposal verification passed 20 focused checks, and all five existing
coupled ground-optics/land regressions passed (including the clocked cold
records and soil-water-to-albedo gradient). Cold-memory initialization also
has an explicit empty-versus-unresolved regression. These are focused
selections, not a new full-suite or historical replay result.

## Source topology installed after the thermal land root

`layered_snow_step(..., remap_layers=False)` preserves layer identities through
heat and liquid percolation. It exports positive heat-stage ice growth as a
refreezing rate before percolation, plus the prepared activity mask. The
covered-area adapter converts those rates to column area once. The legacy
equal-depth path remains the default for earlier component fixtures, and its
output is marked `remapped=True`.

`driver/source_snow_land.py:source_fractional_land_step` selects fixed thermal
layers and runs the actual canopy/ground/soil/snow root before applying source
removal/collapse, combination/division and thermal receipts. Post-transfer
pond excess is routed without reinfiltration. The numerical source energy
change is exposed separately and included explicitly in the energy-input
journal; discarded parcels/runoff enter the output journal. Resolved grain
radii and aerosol stores move with topology, while pre-existing unresolved
columns bypass resolved topology and retain their physical store.

Refreezing diagnostics preserve source fixed-bottom-index lookup after
source layer changes: they are not mass-averaged onto the new layers. Both
allocated fixed-index and final-prefix rates are returned.
`prepare_source_snow_optics` consumes these actual heat-stage rates and the
interception result, avoiding estimates from final ice changes. It composes
the source land result into the existing grain/RT/clock transaction. This
helper applies to a single completed physical record; adaptive hosts still
need accepted-substep integration of snowfall and fixed-index rates before
host-record aging.

This path uses the declared conservative implicit heat/phase/pore algorithm,
not the Fortran's lagged `SoilTemperature` update. Atmospheric aerosol
input/deposition and liquid scavenging are not implemented by this wrapper;
its optical memory is transferred structurally, without inventing forcing.
The evolving-cover/adaptive backend now selects this path when configured,
with accepted-rate and record-commit helpers. The historical vegetation/
forcing example still needs to select it and supply consistent cached SNICAR
layer forcing. Full historical thermal equivalence,
aerosol hydrology and long-run replay remain open requirements.

Validation includes analytical fixed-layer and refreezing/heat-capacity
checks, covered-area scaling, a real fractional heat root followed by source
merge/divide and a coupled temperature gradient, a complete physical → topology
→ grain → optics → clock commit/rollback, and physical collapse and snow-free
records with closed water/energy journals. Seven existing snow heat/layer
checks and eleven fractional-land/water-cycle/shortwave regressions passed.


## Evolving/adaptive memory and host-record rates

`EvolvingLandState.snow_optics` holds `EvolvingSnowMemory` independently of
vegetation auxiliary memory. It contains optical stores and source topology
T/liquid-fraction/activity diagnostics; total snow water and energy remain
only in `land.snow`. `initialize_evolving_snow` attaches this memory from the
given physical state. Restart users should restore their serialized memory,
rather than cold-initialize aerosol mass or replace source phase diagnostics.

`evolving_land_step(..., source_topology_parameters=...)` selects the source
post-root path and carries its memory through activation, collapse, merge and
division. It requires the CH phase model for unresolved-soil coupling and
consistent minimum snow thickness. Supplying source optical memory without
the source backend is rejected, preventing stale memory after legacy remaps.
The adaptive controller normalizes shared initial memory onto land batch axes.

`SnowRecordRates` stores after-interception snowfall and fixed-index
refreezing. `snow_record_rate_template`/`snow_record_rates` connect them to
`interval_proposal` and its accepted-only integration; callers may nest these
rates with cohort-carbon rates in a larger fixed PyTree.
`prepare_record_snow_optics` averages accepted integrals, looks up refreezing
on final source indices and ages grains once over the completed host record.
It uses the retained source phase diagnostics rather than re-equilibrating
merged snow before aging. Incomplete/exhausted records and invalid integrals
cannot produce commit-valid memory.

`commit_evolving_snow_interval` installs aged optical memory inside the
returned evolving state, together with land and held/refreshed clock caches.
The pointwise clock contract is retained; shared-grid batched records need
an explicit per-patch extraction/commit policy. The current tests verify
batched physics/rates, not an automatic batch-clock commit adapter.

Nine new checks pass: evolving state/history, rejection/retry and accepted
rates, adaptive AD/finite differences, shared-memory batching, snow-free cold
initialization, backend configuration, once-per-record aging/fixed-rate lookup,
atomic evolving-state commit and actual exhausted-controller rollback. Twenty
existing controller/clock checks and five existing evolving-land regressions
also pass. This is focused integration evidence, not a new full-suite,
historical forcing replay or source lagged-thermal equivalence result.

## Source audit: cached optical versus current thermal shortwave

A pinned-source audit identifies two distinct budgets that the historical
cutover must preserve. `SurfaceRadiationMod.F90` computes `sabg` from cached
mixed ground albedo, while `SoilTemperatureMod.F90:1694` sets
`sabg_chk = frac_sno_fluxes*sabg_snow + (1-frac_sno_fluxes)*sabg_soil`.
`BalanceCheckMod.F90` uses cached `fsa + fsr` for the solar-radiation check
(lines 965–966) but `sabv + sabg_chk` for the surface-energy check (line 988).
These fractions can differ, including between albedo records. Source
compatibility must report both quantities, rather than forcing them equal.

Six compiled source cases verified the absorption/common-mean branches and
both check expressions. In one controlled case, cached snow fraction .2 and
current flux fraction .6 give `sabg_soil=179.5`, `sabg_snow=77`, cached
`sabg=159` and current `sabg_chk=118` W/m2. Both source checks close when their
respective radiative and thermal sinks are used; their difference is -41
W/m2. The no-layer, no-subgrid and lake branches use a common mean and the
area difference vanishes. This audit supplies balanced sinks in a harness;
it is not a compiled whole heat solve or historical replay.

The reproducible generator is `tools/generate_ground_budget_fixture.py` and
its source/compiler provenance is stored in
`fixtures/ground_budget_reference.json`. `radiation/ground_budget.py` verifies
both journals, with eight source, invalid-input, batch and gradient checks.
`evolving_land_step` retains its strict default and accepts an explicit
`ground_budget_policy='source'` with `cached_snow_fraction` and an independent
`expected_ground_shortwave`. Its `shortwave_budget` reports the area exchange;
the heat input and albedos are unchanged. A physical-step regression compares
strict and source policies and rejects a corrupted optical expectation.

`driver/ground_radiation.py:cached_ground_forcing` stages cached canopy/bare
transmission, separate tile absorption, both budgets, and current-layer snow
redistribution. Two checks exercise cold sentinels, real initialized SNICAR,
changing topology, independent optical corruption detection and gradients.
Finite snow-albedo history is retained even at cached snow fraction zero;
only nonfinite unused padding is sanitized. This preserves the source zero
history if snow appears before the next albedo update.

The evolving driver now accepts `CachedRadiationInputs(clock,direct,diffuse)`
through `cached_radiation`, with `absorbed_shortwave=None`. It applies the
helper after current cover and layer activation. First-slot activity includes
new snowfall that resolves a pack before the thermal step adds its mass.
It supplies the layer profile, tile absorption, cached expectation and canopy
energy absorption together, replacing a mosaic's bare absorption consistently.
The held clock is not refreshed or committed by this operation. Select
`ground_budget_policy='source'` explicitly for source area accounting.
Physiology/PAR must be prepared with the same held clock. Manual tile,
expectation and layer-profile overrides are rejected on this path.

This cutover currently requires `SnowLayers` and source topology. The
vegetation example's `integrate_with_clock(...,source_snow=SnowRecordParameters(...))`
now combines accepted snow and carbon rates, prepares source grain/RT after
the completed interval, and uses the atomic land/vegetation-memory/optical
record commit. Its `integrated_rates` contains `.carbon`, `.snow` and
`.shortwave` (optical/thermal absorption and signed area exchange, J/m2).
Callers must check `committed` before accumulating carbon. Held records still
age snow memory while retaining the optical clock snapshot. Source mode
requires CH phase, initialized snow memory and a fixed-capacity SNICAR clock;
manual next-ground/depth overrides are rejected. Shape/mixing choices in
`SnowRecordParameters` are static configuration closed over by JIT.

The example remains synthetic, with fixed cohorts and rain-only precipitation.
Historical forcing phase,
fully buried/bare structural transitions and the complete cold-start replay
are still open. Full historical cached-layer forcing remains incomplete.

`driver/clocked_carbon_day.py` now supplies atomic record consumption into a
daily carbon buffer and independent water/heat/SW receipts. Clock sequence,
buffer elapsed time, daily horizon and both SW journals are checked before
selecting land, clock and buffer together; failure is sticky. The example's
`advance_clocked_day` composes a source-snow day, stages turnover/allocation,
and gates final land/plant/clock state with independent full-day journals.
Audits retain litter, pending carbon and the complete/prefix buffer. This
fixed-topology daily composition does not provide missing loss/demography
branches or establish original host daily/optical ordering in all regimes.
Only consume its litter/pending receipts when `audit.committed` is true;
failed-day stage fields are proposals, not exported physical fluxes.

Validation of this increment on Mac CPU FP64: the ground albedo, compiled
budget and cached forcing selection passes 25 tests; the evolving physical
land selection passes six tests, including the new explicit source budget
path. Strict/source runs preserve identical physical states while a wrong
cached expectation is rejected. These focused results do not establish a
historical replay or full-model differentiability.

The evolving cached-forcing cutover additionally passes four physical/API/AD
checks: existing resolved pack with source/strict accounting, an empty pack
followed by first snowfall activation and 60/40 redistribution, and rejection
of an ambiguous manual layer profile, and a through-layer-heating solar
gradient checked against finite differences. These exercise real coupled roots,
source topology and independent water/enthalpy ledgers; they use cold cached
defaults and synthetic snow parameters, not reconstructed Panama defaults.
Two existing evolving/manual-forcing regressions also pass after the
ordering change (bulk fractional and source-layer phase-memory paths).

The broad pre-budget/cached-forcing baseline reported **747 passed** in
2623.77 seconds on CPU FP64 (2026-11-09); JUnit independently records zero
failures, errors or skips. It was collected before the ground-budget kernel,
finite zero-cover history fix and evolving cached-forcing cutover, so those
increments are covered by the focused selections above, not by that count.
This overlapped other validation processes and is not a throughput benchmark.
It does not prove historical parity, full initialization or complete dynamics.

A further existing ground-optics/source-evolving/record selection passes
14 tests (1035.76 seconds); it was collected before the evolving cache
cutover and the combined vegetation/snow record increment. Keep that scope
distinct from validation of the new record path.

The combined vegetation/snow record path passes six checks on CPU FP64:
three initially snow-free cases (91.96 seconds) and the same three with a
resolved pack (88.02 seconds). They exercise real FATES physiology and the
coupled heat/water root, accepted composite rates, grain aging and SNICAR
refresh, a following held-optics record with positive GPP, both SW journals
(including nonzero area exchange for resolved snow), and rollback of land,
lagged vegetation memory, clock and rates when cached optics are invalid.
An existing vegetation-only coupled interval also passes (23.55 seconds).
These are synthetic fixed-cohort records with explicit test parameters;
they do not establish historical replay, complete daily dynamics, source
thermal-order parity or long-trajectory AD/performance.

Daily integration validation: six atomic-buffer checks and two 48-record
full-day checks pass on CPU FP64 (eight tests, 87.53 seconds). They cover
once-only consumption, sticky duplicate failure, optical rejection with
nonzero diagnostic totals, midnight crossing, carbon/SW/elapsed corruption,
an independently balanced 86400-second vegetation/SNICAR/allocation day,
and a failed record that stops subsequent physics and restores external
land/plants/clock while retaining only accepted-prefix diagnostics.

After making the plant state a dynamic JIT input, all three daily checks
pass (156.93 seconds), including a two-day composition. Allocated plants
change the next day's geometry; combined carbon, water and heat journals
close with both days' litter/pending receipts retained. This establishes
synthetic fixed-topology feedback, not original host midnight-order parity.
The full 48-record clocked-day leaf-carbon/Vcmax AD versus finite-difference
check also passes (383.69 seconds, grazing disabled), including forward
validity at both perturbations. This is one conditional-path daily gradient,
not long-spinup AD, all-parameter validation or a performance benchmark.
