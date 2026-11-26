# Coupled land energy, layered snow and capillary exchange

`driver.land.land_step` now solves canopy physiology/energy and ground exchange
against evolving soil, pond, snow and aquifer stores. Its ground heat and ET
are calculated rather than prescribed. The optional hydrologic prefix/bedrock
configuration and source modified-potential mode are described in
[subsurface.md](subsurface.md). `driver.water_cycle` remains available
for component experiments with prescribed fluxes. This is a conservative land
physics baseline with fixed vegetation and prescribed per-step radiation;
full CTSM/ELM host parity and historical spin-up remain separate goals.

## Calling the driver

Provide a `WaterCycleState`, grid/hydraulic/thermal parameters, root fractions,
interception/aquifer parameters, a `CanopyEnergyInputs` radiation/weather
record, transfer coefficients and `LandForcing`. The latter contains separate
rain/snow rates, actual precipitation temperature, wind, absorbed ground
shortwave and bottom heat. Rain/snow partition is an explicit caller policy.
Canopy and ground absorbed shortwave must come from the same radiation solve.

`physiology(T, q, rb, btran)` returns the existing `PrescribedCanopyOutput`.
It must recompute leaf physiology using supplied root stress. Compile a closure
around the callback and driver with JAX FP64 enabled. All rates use kg/m²/s
(mm/s), heat W/m² and temperatures K. Leading axes batch columns.

```python
out = land_step(grid, state, hydraulics, thermal, forcing,
                energy_inputs, transfer, physiology,
                roots, closing_suction, opening_suction, dt,
                interception_parameters, aquifer_parameters)
# Accept out.state only if every active column's out.valid passes.
```

The default opts into CH supercooled soil phase equilibrium and pressure-driven
groundwater exchange. Set `phase_change_model=None` for the unfrozen path, or
`groundwater=False` for the old free-drainage boundary. All returned stores are
proposals. Failure flags are propagated; no automatic retry, timestep reduction
or invalid-state acceptance is performed.

## Solve and energy accounting

Interception precedes the canopy solve. Root stress and normalized root uptake
fractions use initial soil state. For each trial ground temperature, the driver:

1. Calculates Kelvin-limited soil humidity or saturation humidity over snow/pond.
2. Solves canopy temperature/humidity, recalculating FATES physiology.
3. Calculates ground sensible/latent/radiative heat with matching vapor supply
   limits in both canopy humidity mixing and ground evaporation.
4. Routes water and advances snow/pond/soil/aquifer heat and phase.
5. Matches trial exchange temperature to the advanced upper soil/snow layer or
   pond mixture, using an implicit scalar root per column.

This couples the ground energy boundary implicitly while retaining sequential
flow/advection/phase and below-column aquifer updates. Positive snow/pond vapor
fluxes are store-limited consistently with canopy humidity; dew is unrestricted.
Soil extraction still fails if its implicit solver cannot supply demand.
Wet canopy evaporation is applied once to intercepted stores; the canopy solver
and water router independently propose the same final stores.

`energy_residual` checks total modeled enthalpy change against net radiation,
precipitation enthalpy, canopy/ground sensible and latent losses, runoff,
baseflow and prescribed bottom heat. Internal root-water, infiltration,
snow–soil and aquifer–soil transfers cancel. `water.water_residual` checks all
water stores. Valid proposals require |energy residual| < 1e-4 W/m² and a
surface-temperature residual < 1e-6 K, plus all component validity checks.

Canopy intercepted stores use **zero sensible capacity at freezing**, with
snow latent storage −Lf times intercepted snow. This is an explicit model
choice, not a foliage/biomass heat-storage port. Intercepted precipitation's
sensible heat and root-water sensible heat enter canopy energy. Snow canopy
loss/deposition accounts for its changing latent store. Ground snow uses
Lv+Lf for sublimation and exports the corresponding ice enthalpy; liquid
uses Lv and liquid sensible enthalpy. This avoids counting fusion twice or
omitting it during simultaneous melt and evaporation.

The default holds transfer coefficients fixed during a step. To solve
atmospheric stability too, pass `canopy_solver(inputs, physiology, initial_T)`
returning `SurfaceCanopyOutput` from `solve_surface_canopy`. Use its
`warm_start=True` option for a fixed-transfer seed before the joint stability
root. A residual-decreasing line search damps the clipped Newton updates.
The callback must preserve the driver's humidity limit, beta evaporation and
litter resistance choices; do not override litter resistance on wet surfaces.
The land driver uses the returned transfer and canopy-air temperature for
its ground fluxes, and propagates atmospheric convergence failures.

## Layered snow

Use `state.SnowLayers(water, enthalpy, depth)` with a fixed trailing slot count
instead of bulk `SnowState`. Empty trailing slots are zero. `snow_layer_depth`
sets the target layer thickness. Conservative geometric overlap splits/merges
layers as depth changes; deep packs use thicker layers at allocated capacity,
retaining all mass/energy. Counts and activation thresholds are nondifferentiable;
within a fixed topology, the heat root uses implicit gradients.

`biogeophys.snow_layers` implements implicit internal/basal conduction,
enthalpy phase equilibrium, a top-down liquid cascade with refreezing,
sublimation/frost and optional compaction. Source destructive metamorphism and
Anderson overburden compaction preserve mass/enthalpy while reducing depth.
Supply `SnowCompactionParameters(viscosity, density_threshold,
temperature_factor)` explicitly. Example values are illustrative, not recovered
historical defaults. Anderson overburden has compiled local Fortran fixtures.
The bulk snow path also supports vapor exchange and optional compaction.

Snow assumes complete ground cover during a selected snow step. New ponding
selects the pond boundary on the next step; complete melt uses the final
liquid drainage temperature for exchange. The split treatment is not an exact
within-timestep surface-class transition algorithm. Optional pond freezing
is described below. Fractional snow/pond coverage, SNICAR, grain/aerosol aging,
wind drift and original host layer-topology heuristics remain outside this
baseline. Unsupported or failed proposals must not be accepted.

## Groundwater boundary

`soil_column_step(..., bottom='aquifer', water_table_depth=...)` uses signed
Darcy flow between the lowest hydrologic node and a below-column water table.
CH entry head is −saturated_suction at that table; gap conductivity uses the
same CH power law at the gap midpoint and a harmonic mean with bottom-layer
conductivity. Hydrostatic CH profiles produce zero flow. Drier bottom soil
receives capillary supply; wetter soil recharges the aquifer. Soil flow uses
initial water-table depth, then the aquifer advances storage, temperature,
specific yield, depth and baseflow. Negative exchange carries aquifer T;
positive exchange carries old bottom-soil T.

This pressure closure is a documented finite-volume baseline, distinct from
the host zq/water-table-equilibrium linearization. An unfunded capillary flux or
a water table rising into soil invalidates the proposal. The optional moving-table groundwater, saturation-return and perched-drainage paths are documented in subsurface.md.
Separate thermal/hydrologic depths and dry bedrock are now supported, as are
source equilibrium profiles and perched diagnostics; see [subsurface.md](subsurface.md). The aquifer must remain liquid (T >= 273.15 K).

## Validation and runnable example

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/land.py
python gpu_ctsm/tools/generate_hydrology_fixture.py
```

The example runs 48 synthetic half-hour steps with actual ported FATES
physiology and Norman radiation, including rain, pond evaporation and aquifer
exchange, followed by a cold multilayer snow/frozen-soil step. It requires
valid flags before accepting states. Existing forcing policies and example
vegetation/parameters are illustrative, not historical replay.

Tests check whole-land heat/water ledgers, canopy ET applied once, funded and
unfunded capillary supply, snow sublimation and canopy snow, compiled batches,
atmospheric stability coupling and a finite-difference comparison through two
land steps. Component tests cover hydrostatic zero flow, signed exchange,
conservative snow split/merge, compaction against Fortran, conduction,
refreezing, melt, frost and snow heat gradients. These establish supported
numerics; MacBook long-run performance and spin-up gradients remain unmeasured.


## Pond freezing and transfer to snow

Set `pond_freezing=True` on `land_step` or `water_cycle_step` to freeze
pond water and subfreezing surface returns. The default remains the existing
liquid-only path. Surface enthalpy is partitioned into liquid and ice before
infiltration/runoff; only liquid can leave through those routes. The frozen
mass and enthalpy are transferred into the snow store, consistent with the
host's choice of destination. SurfaceRouting now reports `frozen_water` (mm)
and `frozen_enthalpy` (J/m2); these must be retained by standalone callers.

For partial freezing, residual liquid and exported ice are at the freezing
point. For complete freezing, excess cooling becomes ice sensible enthalpy,
using physical ice heat capacity. Empty stores cannot absorb orphan heat.
Bulk snow receives the transfer directly; padded snow receives it in its
bottom active layer, or its first slot if previously empty. Dense pond ice
adds its physical volume and any additional refreezing expansion is retained.
This does not implement the source fractional-cover snow-depth formulas.

`biogeophys.pond_freezing.source_pond_freezing` separately ports the source
`PhaseChangeH2osfc` pond-only temperature/mass/latent adjustment. Five freshly
compiled Fortran cases cover warm/no-cover, partial, complete and fractional
freezing with a heat-flux derivative. In the fully frozen branch, the source
explicitly uses liquid heat capacity to cool ice and acknowledges that
approximation in its comments. The conservative enthalpy route intentionally
uses ice heat capacity, so complete-freezing temperatures should not be
claimed as full host parity. The current split ordering and full-cover surface
selection are also distinct from the host fractional surface solve.

The global ledger includes the transferred ice's fusion and sensible heat
once, as snow storage. No latent cooling is added a second time. Ground
exchange uses the initial cover regime during this step; the following step
uses the newly formed snow. Within-step cover transitions and fractional
areas remain required work. Tests cover transfer into empty bulk/layered snow,
existing bottom-layer mixing, budgets, batches and gradients, plus a coupled
pond-freezing step and its following snow-covered step.

After the pond-freezing increment, the full MacBook CPU suite passed:
206 tests in 154.86 seconds. This includes five compiled source-adjustment
cases and the conservative freezing/next-step snow budgets. It does not
establish full source thermal-order parity, fractional-cover fidelity,
historical replay or long spin-up gradients.


## Microtopographic surface-area building blocks

`biogeophys.surface_fractions.surface_fractions` ports the ordinary-soil
`BulkDiag_FracH2oSfc` equation for pond area from surface storage and
microtopographic standard deviation (metres). It returns the unadjusted pond
area, snow/pond overlap adjustment, separate albedo/flux bare fractions and
the source tiny-pond transfer. Snow fractions are supplied by the caller;
snow-cover history is not reconstructed by this routine.

The local host runs ten Newton iterations. Set `iterations=10` to reproduce
that calculation; the default 40 iterations resolves smaller nonzero stores.
The inversion residual is explicit and invalidates an unconverged estimate.
The Gaussian CDF uses erfc to reduce lower-tail cancellation. Gradients follow
the executed iterations, with piecewise changes at the tiny-store and overlap
thresholds. The tiny-store cutoff is the source 1e-8 mm.

`transfer_tiny_pond` applies the corresponding pond-to-top-soil water flux
and transports its sensible heat. It mixes the recipient at fixed ice mass;
pore capacity and phase equilibrium must be checked by the eventual driver
integration. Diagnosing zero pond area never discards pond water or heat.
This is a transfer stage, not a completed land timestep.

The fixture generator compiles the extracted pond-area and overlap equations.
It uses gfortran's intrinsic erf; the external host `shr_spfn_erf` wrapper is
not linked, as recorded in metadata. Seven cases cover ordinary/dry/tiny
ponds, both overlap branches, no overlap and source nonconvergence.
Nine tests pass, including conservation, batches and finite-difference
gradients. These kernels are not yet wired into the land exchange solve:
full fractional-cover validation still requires separate surface exchange,
snow-cover evolution and transition handling.


## Swenson–Lawrence snow-cover history

`state.snow_cover.SnowCoverState` stores albedo/flux fractions, covered-area
depth and integrated snowfall. The integrated quantity is a history index,
not an additional water pool. `biogeophys.snow_cover.update_snow_cover`
ports the ordinary-soil sequence `UpdateSnowDepthAndFrac` followed by
`AddNewsnowToIntsnow` from the local SwensonLawrence2012 module. Inputs include
SWE before new snowfall, the preceding melt indicator, new snowfall amount,
fresh-snow density and explicit accumulation/melt/history-cap parameters.

The melt exponent is supplied explicitly; ordinary-soil source initialization
uses `n_melt_coef / max(10, topo_std)`. The source Niu–Yang alternative cannot
be used with subgrid fluxes, so it is not substituted for this history-based
fractional-cover path. Urban/glacier specializations are not implemented here.

Accumulation increases cover by a tanh snowfall term. Positive preceding melt
selects the cosine depletion curve. Depth increases using the snow-covered
area when subgrid fluxes are enabled. After accumulation, the source resets
integrated snow from cover/SWE, caps it at 1e8 mm, then adds the new snowfall
again. The source comments question this extra addition; the port preserves
it for parity instead of silently changing the history law.

Clipped melt endpoints and full cover use explicit branch derivatives.
The inverse history cap masks its inactive singular expression before AD.
Interior history/cover gradients are tested by finite differences; derivatives
at topology/regime thresholds are not globally smooth.

Six freshly compiled source cases cover first snowfall, accumulation, melt,
simultaneous melt/snowfall, zero snow and a saturated melt ratio. Additional
tests cover history evolution, batches, composition with pond overlap,
invalid inputs and gradient behavior at full cover/history caps. These
components still require driver integration. In particular, existing thermal
snow layers use column-area storage/geometry, while this source depth is over
the covered area; using them interchangeably would alter conductivity and
heat storage. No full fractional land trajectory is claimed yet.


## Fractional canopy/ground exchange boundary

`biogeophys.fractional_exchange.GroundTiles` supplies ground-area fractions
and distinct tile temperatures, humidities, emissivities, litter/beta/vapor
resistances and optional evaporation supply caps. Arrays have a trailing tile
axis; leading axes are columns/members. Fractions sum to one. Positive supply
caps use **tile area**, so a store on column area must be converted consistently
by the eventual fractional land driver. Dew bypasses positive evaporation caps.

Pass this tree as `CanopyEnergyInputs.ground_tiles` to the canopy solvers.
The sensible boundary is the area-mean temperature under the current shared
below-canopy transfer convention. Vapor uses a sum of tile conductances and
humidity sources, each with its own dew and supply branch. The canopy
radiation boundary is the emissivity-weighted fourth-power temperature;
it is not the fourth power of the sensible temperature. Zero-area payloads
are sanitized before nonlinear arithmetic. Active invalid tiles invalidate
the combined solve.

`fractional_ground_exchange` calculates each surface's local exchange with
the same solved canopy-air state and transfer, then integrates by area.
Absorbed shortwave and latent heat are per tile; snow can therefore use its
sublimation latent heat while soil/pond use vaporization. Its `local` result
has a trailing tile axis and its `total` result is per column area. This
extends the existing source-checked local flux laws and nonlinear closure;
the full host fractional iteration and coupled storage ordering have not been
reproduced.

The fixed-transfer canopy and atmospheric-stability canopy drivers both
support this boundary. Tests check heat and vapor exchange into canopy air,
longwave aggregation against separate single-surface evaluations, the
single-surface root limit, evaporation caps/dew, inactive masks, batches and
implicit finite-difference gradients. These tests validate an exchange
boundary with prescribed tile states.

`land_step` rejects `ground_tiles` because it selects one cover class.
Use the separate `fractional_land_step` described below for a prescribed-cover
fractional state advance. Snow-cover history and within-step transitions
remain additional work.

After the fractional canopy boundary increment, the full MacBook CPU suite
passed: 231 tests in 154.95 seconds, including existing Fortran canopy cases,
fixed-transfer and stability roots, coupled legacy land budgets and the six
new fractional exchange/integration checks. Fractional land storage/thermal
advancement remains unfinished; this run does not establish a fractional
stateful land trajectory.


## Prescribed-cover fractional land advancement

`driver.fractional_land.fractional_land_step` advances the existing
`WaterCycleState` with three surface temperatures and one shared canopy-air,
soil and groundwater column. Supply `FractionalSurfaceInputs` containing
fractions in the order **soil, snow, pond**, absorbed shortwave per tile area,
and tile emissivities. The area-weighted shortwave must match
`LandForcing.ground_shortwave`; disagreement invalidates the proposal.
All existing state water, enthalpy and snow depth remain per COLUMN area.

Each outer root evaluation calculates tile humidity/resistances/supply,
solves the FATES canopy (or optional atmospheric-stability callback), and
routes area-weighted evaporation and heat into their corresponding stores.
Pond basal heat enters the soil and leaves the pond once. Snow basal heat
enters the shared soil through the snow solve. Root/precipitation heat,
canopy phase storage, individual vapor enthalpies, runoff and baseflow are
included in the whole-column ledger.

`biogeophys.snow_area.covered_snow_step` divides snow water, enthalpy and
depth by covered fraction before evaluating physical snow conduction,
compaction and layer remapping. Dividing depth alone would change density
and dividing mass alone would change heat capacity inconsistently. Rain is
uniform over tile area; all snowfall is assigned to the snow-covered area.
After the local solve, stores and fluxes return to column area. Uncovered
rain mixes with snow drainage using its transported heat. Remapping target
depth is measured over covered area. A nonzero snow store with zero snow
fraction is rejected rather than discarded.

The water router accepts `snow_fraction` for this area conversion. It also
accepts a distinct `snow_vapor_temperature` in `WaterCycleBoundary`, so snow
and pond vapor enthalpy need not use one temperature. Positive supply caps
are converted from available column stores to local tile area; soil
extraction retains its implicit validity checks. Newly melted water is
routed conservatively but is not anticipated in the initial pond-vapor cap.

The driver solves a three-component implicit temperature root. Inactive
surfaces have fixed placeholder temperatures and zero area contribution.
Surface outputs are in trailing soil/snow/pond order; local ground fluxes
are per tile area and their totals are per column area. Proposed states
require every validity flag, temperature residual below 1e-6 K and whole-land
energy residual below 1e-4 W/m2. The method retains the existing split
soil-flow/phase and snow algorithms; original host iteration/order parity is
not claimed.

Fractions are supplied and held during this step. Source cover/history
kernels and tiny-pond transfer are connected by the evolving-cover driver
described below. A caller must update cover before the following step when snow melts
out; nonexistent nonzero snow cover is invalid. Within-step cover switching,
fractional microtopographic infiltration/runoff and snow radiative aging are
not completed by this prescribed-cover increment.

Tests cover explicit covered-area snow conversion and uncovered rain heat,
a mixed three-surface root, bulk/layered snow, batches, two-step gradients,
the single-bare-surface legacy limit, and frozen soil/pond phase budgets.
`examples/fractional_land.py` runs four half-hour steps with actual ported
FATES physiology. It completed with maximum water residual 8.94e-14 mm and
energy residual 9.19e-7 W/m2; final soil/snow/pond temperatures were
285.062, 273.15 and 286.333 K. These are synthetic, uncalibrated inputs with
prescribed fractions.

After the prescribed-cover fractional state advance, the full MacBook CPU
suite passed: 236 tests in 186.69 seconds. The new five tests include
covered-area conversion, mixed/bare limits, layered snow, batches, repeated-step
gradients and frozen soil/pond phase budgets. This validates supported
prescribed-cover numerics; evolving cover, within-step transitions and
historical replay remain outside that evidence.


## Evolving snow and pond cover

`state.evolving_land.EvolvingLandState` contains the physical land stores,
`SnowCoverState` history and preceding snow drainage (mm/s per column).
`driver.evolving_land.evolving_land_step` connects the source cover kernels
to `fractional_land_step`. Supply `EvolvingCoverParameters(micro_sigma,
SnowCoverParameters(...))`, local soil/snow/pond absorbed shortwave and tile
emissivities. The wrapper replaces the scalar ground-shortwave forcing with
their diagnosed area-weighted value. Radiation remains prescribed; its
canopy and tile absorption must be calculated consistently.

Before the root, the wrapper transfers source tiny-pond water and sensible
heat to top soil and restores the selected phase equilibrium. This transfer
is included in the outer water/enthalpy ledgers. It then forecasts intercepted
throughfall, raises integrated snowfall to at least current SWE as in
`SnowHydrologyMod`, and uses preceding snow drainage to select the source
depletion curve. Uncovered rain is excluded from that drainage history.
Swenson–Lawrence cover/history and microtopographic pond overlap determine
the fractions used by the physical advance.

The history depth is synchronized from physical column snow thickness and
the previous covered fraction. When area changes, old covered layer thickness
is preserved by re-expressing its column depth on the new area. New snowfall
depth is added by the physical snow solve only once; the cover kernel's depth
update is not applied a second time. Physical snow uses the adjusted flux
area and the existing conservative layer algorithms. This selected ordering
does not establish full host-order parity, including overlap/compaction
details.

After the advance, the wrapper retains covered depth from the actual layers,
adds frozen pond water to integrated-snow history as in the source pond phase
routine, carries snow drainage, and resets cover/depth when the pack vanishes.
The history variables are never added to mass/heat budgets.

`EvolvingLandOutput` reports the used fractions, source cover update, tiny
transfer, fractional land result, final extended state and whole-interval
water/energy residuals. Commit the state only if its outer `valid` passes;
the inner land result alone is insufficient. Fractions remain fixed within
the interval. Newly frozen pond ice at zero snow area uses the unresolved
shared-temperature path described below. Strong area changes producing
invalid snow density/pore geometry remain rejected proposals.

Tests cover an ordinary evolving step and its successor, tiny-pond transfer,
first snowfall, melt-out followed by bare ground, layered snow, batches and a
two-step finite-difference gradient. The former negative pond-ice test now
checks creation of a valid unresolved store sharing top-soil temperature.

`examples/evolving_land.py` completed eight half-hour steps using ported FATES
physiology, with changing snow/pond area and pond depletion. Maximum water
residual was 1.14e-13 mm and energy residual 1.30e-6 W/m2; final soil/snow/pond
fractions were 0.78353, 0.21647 and 0. These illustrative inputs are not a
historical replay. Within-step cover events and fractional host routing
remain required work.


The next transition has a concrete source path: `SoilTemperatureMod` adds
`cpice*h2osno_no_layers` to top-soil heat capacity (local line 884), and its
phase-change loop melts this unresolved snow through the top layer. That
shared-temperature reservoir is now implemented by the operator and routing
described below, without assigning an arbitrary snow cover fraction.

After evolving-cover integration, the full MacBook CPU suite passed:
241 tests in 241.20 seconds. The five new tests cover ordinary cover
evolution, first snowfall/tiny stores, gradients/batches, melt-out/layered
history and the then-rejected pond-ice case. This was an intermediate
milestone; subsequent work below replaces that rejection with an unresolved
reservoir transaction.


## Shared top-soil/unresolved-snow thermal operator

`phase_heat_step(..., unresolved_snow=SnowState(...))` now supports a thin,
unresolved ice reservoir outside soil pore volume. The supplied
`initial_enthalpy` remains soil energy only; snow mass, enthalpy and depth
are supplied separately. The top heat root inverts their combined energy
using the CH soil phase law. Resolved deeper layers and dry bedrock retain
their previous behavior. The standalone operator currently requires
`phase_model='clapp_hornberger'` and explicit retention parameters.

`decode_unresolved_snow` keeps all unresolved snow frozen below freezing and
adds `cp_ice*M_snow` to the shared heat capacity. At freezing the snow melts
into a separate output while CH soil is liquid; excess energy subsequently
warms soil. Meltwater leaves at freezing and therefore carries zero reference
enthalpy. Soil total water remains unchanged: moving snow melt into the soil
state without routing/infiltration would count it in the wrong reservoir.

`PhaseHeatStep.unresolved_snow` reports retained ice/enthalpy and the
source proportional depth reduction. `snow_melt` is exported mass in mm
over the step, not a flux. The caller must route it to surface water, and the
operator's energy residual includes remaining snow enthalpy. No ice mass
outside soil is included in the pore-capacity test. This conservative
equilibrium extension preserves the source capacity and melt-priority
building blocks; it does not reproduce the host lagged thermal/phase order.

The fixture generator compiles extracted top-layer ice-capacity and
unresolved-snow melt expressions from `SoilTemperatureMod`. Three source
cases cover no melt, partial melt and complete melt with heat left over.
Tests check cold/partial/complete equilibrium, explicit meltwater routing,
mass/enthalpy closure, empty-reservoir equivalence, batches, cold-soil/new-ice
mixing, and multilayer/bedrock conduction with finite-difference gradients.

The operator now participates in the evolving-driver transaction described
below: storage classification, soil heat/advection, meltwater routing and
creation all use the same explicit reservoir. Exact host activation heuristics
and within-step subdivision remain separate work.

At zero unresolved mass and exactly freezing, the inverse retains the ordinary
soil temperature derivative rather than applying a snow-melt plateau. The
endpoint regression compares both the direct inverse and the heat-step
gradient with the existing snow-free solver.

With the endpoint correction included, the fresh full MacBook CPU suite
passed: 255 tests in 247.92 seconds. Fourteen new tests cover the unresolved
thermal operator and routing primitives. That run preceded the coupled
unresolved-snow transaction described next.


## Unresolved-snow transaction in the evolving driver

The shared thermal operator is now connected through `soil_column_step`,
`water_cycle_step` and the evolving land driver. `EvolvingLandState` adds a
boolean `unresolved_snow` classification (default false); physical snow mass,
enthalpy and depth remain in `state.land.snow`. This flag is metadata, not a
second snow reservoir. With padded snow, unresolved storage occupies the first
slot. This path requires the CH soil phase model.

For an unresolved column, the resolved-snow solve receives zero snow stores.
The column heat solve receives its separate unresolved ice/energy; returned
meltwater is routed to pond/runoff at freezing after infiltration. It is not
silently inserted into soil liquid. The column energy residual includes the
unresolved reservoir's change. Resolved and unresolved columns can share a
compiled batch.

When pond freezing creates ice at zero diagnosed snow area, the router adds
it to physical snow storage and conservatively equilibrates it with the top
soil. Snow stays outside pore volume. Any further melt returns to surface
water in a separate final routing stage. The fractional root uses the final
pond mixture temperature, and the global heat ledger includes runoff from
each routing stage with its own temperature. This is a conservative split
equilibrium ordering, not the host's exact lagged phase iteration.

The water-cycle output exposes `unresolved_surface` and the final
`unresolved_snow_mask`; the soil-column output exposes intermediate
`unresolved_snow` and `snow_melt` (mm per step). Component outputs describe
stages, while `state` is the canonical final store. Do not sum intermediate
snow diagnostics as extra mass pools. The resolved-snow diagnostic residual
does not replace the whole-store water/energy checks.

Source snow-cover validation now accepts a zero-area pack only when its
caller explicitly supplies the unresolved classification and no fresh snow
requires accumulation cover. Source cover equations themselves are unchanged.
The evolving wrapper carries that class through cold intervals, resets it
after melt-out, and can activate covered snow when fresh snowfall supplies a
positive diagnosed fraction. It also carries unresolved meltwater into the
previous-drainage history used by the cover law.

The earlier negative pond-ice test is now a positive creation/shared-temperature
test. New tests cover meltwater return, a second cold step, thaw and the
following pond step, padded storage, batches, a finite-difference gradient,
and activation after snowfall. `examples/unresolved_snow.py` completed 16
FATES steps through freezing, persistence and complete melt-out: final snow
0 mm, maximum water residual 2.28e-13 mm and energy residual 1.77e-6 W/m2.

Fractions are still held within each physical interval. Full event
subdivision, exact host resolved-layer activation/merging thresholds and
fractional routing are not established by this increment. The existing
geometric layer algorithm governs covered activation. This remaining work
must not be hidden by setting an empirical snow fraction for pond ice.

After unresolved-snow routing integration, the full MacBook CPU suite passed:
260 tests in 369.49 seconds. The five new routing tests and the updated
evolving-cover creation test cover the previously rejected pond-ice case.
The full run includes the existing source fixtures, land budgets and gradient
checks. Exact host layer-activation rules and within-step event subdivision
remain unfinished.


## Source snow activation and collapse operators

`biogeophys.snow_representation.snow_layer_decision` ports the ordinary-soil
`BuildFilter_SnowpackInitialized` and whole-pack `CombineSnowLayers` tests.
Inputs include integer resolved-layer count, column SWE, covered-area depth,
snow fraction and an explicit `dzmin(1)`. Activation at the threshold uses
**fraction times covered depth**, with a >= comparison. An existing pack
collapses below that depth or below 50 kg/m3 bulk density. The density boundary
itself remains resolved. Empty snow resets resolved status. Density is
reported with `density_defined`; zero area has no defined density.

`activate_unresolved_snow` stages the source ice transfer into one explicit
slot and clears other padded slots. It preserves existing enthalpy and column
depth. The source's separate temperature initialization uses
`min(Tair, Tfreeze)`; blindly resetting an existing reservoir to that
temperature could change its energy. This transfer deliberately does not
perform that reset without a compensating heat policy. It is not a claim of
full `Bulk_InitializeSnowPack` parity.

`collapse_snow_layers` separates snow ice and liquid using their enthalpy.
Ice and its enthalpy become one unresolved store; liquid and its sensible
heat move to top soil, matching the source ordinary-soil mass destination.
Retained depth follows the source pack depth until no ice remains. The liquid
mixes with top-soil heat capacity at fixed soil ice in this transfer stage.
Soil phase equilibrium and unresolved-soil thermal equilibration follow.

If a top-soil liquid capacity is supplied, `requires_redistribution` exposes
overflow. No water is clipped. A transfer's `valid` only certifies that
staging operation; the caller must complete pore redistribution, phase and
whole-land budgets before accepting a timestep. Tests compose collapse with
both the unresolved phase inverse and upward saturation routing and retain
all exported water/heat.

The fixture generator compiles extracted activation, collapse and mass
assignment expressions from the pinned `SnowHydrologyMod`. Nine decision
cases include area weighting, either side of the depth threshold, the exact
density boundary, empty snow and zero-area unresolved snow. Three mass cases
cover pure ice, mixed snow and all liquid. Sixteen new tests also cover
invalid geometry, inactive columns, batches, activation enthalpy, transfer
gradients and explicit saturation overflow. Together with the unresolved
thermal suite, 30 targeted tests passed in 11.04 seconds. The full suite was
not repeated for these isolated new kernels.

These operators are not yet wired into evolving land. In particular, the
source can retain unresolved snow with positive diagnosed snow fraction;
its surface exchange must be supported before source thresholds can replace
the current geometric layer handling. Lake-specific criteria, internal
neighbor merge/split heuristics and complete event subdivision remain
separate requirements. Merely setting the unresolved flag when a threshold
is crossed would not complete that physical transaction.


## Positive-area unresolved snow and source depth activation

The evolving CH driver now supports unresolved snow at positive diagnosed
cover. The snow exchange temperature equals the advanced top-soil temperature;
its area-weighted heat enters the shared soil/snow enthalpy solve. Rain
bypasses the unresolved reservoir and can supply the pond, while snowfall and
frost add ice. Snow vapor supply excludes rain. Signed vapor carries ice or
liquid phase enthalpy according to its exchange temperature. A compensating
soil heat term keeps the transient snow representation as pure ice and
conserves energy even when warm vapor removes the entire reservoir. An
unmet vapor demand invalidates the proposal.

`EvolvingCoverParameters.minimum_layer_depth` defaults to the source ordinary-
soil `dzmin(1)=0.010 m`. Before the advance, the source decision uses diagnosed
area times updated covered depth to activate an unresolved pack, including
first snowfall on an empty column. Activation preserves existing snow energy;
it deliberately does not reproduce the source air-temperature reset. The
resolved class is held through that interval. Subsequent drainage history
subtracts uncovered rain using the resolved exchange fraction, so rain
bypassing a positive-area unresolved pack does not become snowmelt history.

The earlier statements that positive-area unresolved exchange and activation
were unconnected describe the preceding milestone. Whole-pack collapse,
neighbor layer rules, source temperature-reset energy policy and within-step
event subdivision remain unfinished. Threshold topology is discrete;
gradients describe a fixed active branch.

Validation on 2026-11-07 used JAX CPU FP64. The full 283-case regression
sweep passed 281 cases in 461.53 seconds; its two failures were old
expectations collected before the test updates: shallow snowfall retained on
warm soil, and activation from snowfall below the source depth threshold.
The warm-soil case now checks complete melt and drainage history; the
activation case supplies enough snowfall to exceed dzmin(1). Both corrected
cases passed on the final `pytest tests -q --lf` rerun (23.71 seconds). The
additional rain-bypass test passed separately, bringing coverage across these
runs to 284 distinct cases. A fresh all-green full sweep was not repeated
after these test-only updates. The new checks include positive-area
persistence, source activation, sublimation/frost/full depletion energy,
batched exchange, unmet-supply rejection and a two-step trajectory gradient
against finite differences.


## Coupled whole-pack collapse and frozen saturation

The evolving CH driver passes `minimum_layer_depth` into the water-cycle
advance as `snow_minimum_layer_depth`. After resolved snow, soil, groundwater
and pond freezing advance, the ordinary-soil source decision tests the
remaining pack's column-area depth and density. Below dzmin(1) or 50 kg/m3,
resolved ice becomes unresolved snow and retained snow liquid enters top soil.
Empty resolved packs also retire. No ice or liquid is discarded. Lake/urban
variants and internal neighboring-layer rules remain outside this path.

`equilibrate_snow_collapse` completes the conservative source mass transfer.
It shares temperature between top soil and retained snow and jointly enforces
the CH liquid relation and soil pore volume. At a cold trial temperature,
with original soil mass W, liquid L is bounded by both the CH unfrozen-water
limit and the all-liquid pore capacity. Retained ice is
`min(W-L, 917*(porosity*dz-L/1000))`; the remaining mass leaves as liquid.
The scalar enthalpy root includes that export's sensible heat. At freezing,
snow can partially melt; above freezing it melts completely and leaves at
freezing with zero reference enthalpy. Exported soil liquid carries sensible
heat at the shared temperature. This avoids routing liquid before phase and
then leaving pore expansion unresolved after freezing.

`WaterCycleOutput.snow_collapse` exposes the source transfer and joint phase
diagnostics. `collapse_surface` routes exported liquid and snow melt with
zero reinfiltration during that same interval; its liquid can remain in the
pond or run off. With `pond_freezing=True`, cold export can freeze in the
pond, and that ice/energy joins the final snow reservoir. Without pond
freezing, an unsupported cold liquid pond proposal remains invalid. The
canonical final physical stores remain exclusively in `state`.

Resolved snow exchange uses its pre-collapse surface temperature over the
interval. The post-collapse transfer participates in final soil/pond targets
and whole-land water and heat budgets. Melt from shared-snow equilibration
contributes to drainage history; liquid sent directly to soil is not mislabeled
as snow drainage. New ice from collapse surface routing enters snow history.
When final snow mass is zero, integrated snow history resets to zero,
matching the empty-pack reset in `CombineSnowLayers`. A following interval
uses the returned unresolved flag and shared-soil exchange. Topology is discrete, and AD differentiates each supported branch.

This integrates the previously isolated pack-collapse operator. The phase and
heat treatment is a conservative equilibrium extension, not a claim of exact
host operation/iteration ordering. Within-step event subdivision, source
activation-temperature reset, internal layer rules and general soil-column
phase-expansion redistribution remain unfinished.

Run the illustrative FATES collapse-to-thaw trajectory with:

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/unresolved_snow.py --collapse
```

All 16 steps passed, exercised collapse and unresolved persistence, and
ended with zero snow and zero snow history. Maximum residuals were
1.1368683772161603e-13 mm water and 7.8372379874736e-7 W/m2 energy. Forcing,
radiation and structure remain illustrative; this is not historical replay.

Validation for the collapse increment: the full CPU FP64 sweep passed all
301 collected tests in 565.44 seconds. The additional two-step collapse/
shared-phase gradient test passed separately in 134.85 seconds, bringing
coverage to 302 distinct tests. The later empty-history reset was checked
with all five evolving-cover tests (65.18 seconds) and the FATES example
above; the full sweep was not repeated for that final history-only change.
The new numerical checks cover cold/warm saturated equilibrium, no-overflow
parity with the earlier phase inverse, freeze-induced excess, liquid-to-soil
versus melt-to-surface routing, padded stores, inactive collapse branches,
depth and density decisions in the driver, batches, independent water/heat
ledgers and finite-difference gradients.


## Refinement within forcing intervals

The previously missing bounded interval controller is now implemented in
`driver.evolving_interval`. It retries changed snow/pond states on shorter
steps, re-diagnoses cover after each accepted advance, integrates external
water/energy fluxes and rejects failed or exhausted transactions. The existing
physical advance is unchanged apart from the improved near-liquidus CH
inverse. Event brackets have explicit finite resolution; topology and time-
grid decisions remain discrete. See [evolving_intervals.md](evolving_intervals.md)
for the callback/forcing contract, batch policy, traces, differentiation
limits and the FATES `--collapse --substeps` demonstration.

After interval refinement and the liquid-fraction CH inverse, all 314 tests
passed in the full CPU FP64 regression run (996.57 seconds). The adaptive
16-record FATES example also passed. See the interval document for its
accepted/rejected steps, residuals and conditional-gradient scope.


## Vegetation and bare-ground coupling

An optional `CanopyMosaic` now combines local vegetated canopy/ground exchange
with direct-atmosphere bare-ground exchange over the shared soil/snow/pond
column. Intercepted stores and final water/enthalpy ledgers use column area;
canopy diagnostics retain vegetated-area units. The interval adapter carries
this area factor explicitly. Current plant pools and diameter provide
geometry, attenuation and trial physiology through `driver.vegetated_land`.
A two-day warm trajectory checks carbon, water, heat and a through-trajectory
trait derivative. See [vegetated_land.md](vegetated_land.md) for source
boundaries, precise units, measured residuals and remaining configurations.
