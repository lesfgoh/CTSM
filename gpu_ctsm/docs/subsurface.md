# Thermal depth, bedrock and source groundwater calculations

The column and land drivers now separate a static hydrologic prefix from the
full thermal grid. Water and roots occupy the first H layers; temperature and
conductive heat occupy all N layers. Deeper layers contain no prognostic water
and use explicit bedrock thermal properties. The default H=N retains the
previous all-soil regression path.

## Configuration and state

```python
from gpu_ctsm.biogeophys.soil_domain import BedrockParameters, hydrologic_grid

hydro_grid = hydrologic_grid(thermal_grid, hydrologic_layers=10)
state = explicit_soil_state(thermal_grid, porosity, temperatures, saturation,
                            hydrologic_layers=10)
out = soil_column_step(thermal_grid, state, hydraulics, thermal, boundary,
                       roots, closing_suction, opening_suction, dt,
                       hydrologic_layers=10, bedrock=BedrockParameters())
```

H must be a Python integer fixed for a compiled group, with 1 <= H <= N. The
hydrologic grid preserves the prefix interfaces and centers of the thermal
grid, including a non-midpoint legacy last node. The land/water-cycle path
requires at least three hydrologic layers for source infiltration capacity.
Group columns with different H before JIT; H is not differentiable.

`SoilState.temperature`, `liquid` and `ice` retain the full trailing N-layer
axis. Water and ice below H must be exactly zero; violations invalidate the
proposal. Hydraulic properties and root fractions may have H entries or N
entries. Full-length root arrays must be zero in rock, or the proposal fails.
Recompute/normalize roots on the hydrologic grid; truncating a full thermal
root distribution is not a valid reconstruction. Thermal material arrays may
be scalar, full length, or an H-layer prefix whose deeper placeholders are
overridden by rock properties. Temperatures must cover the full thermal grid.

`BedrockParameters(heat_capacity, conductivity)` defaults to local
`clm_varcon` constants 2e6 J/m³/K and 3 W/m/K. These are pinned-source choices,
not recovered historical BCI settings. Bedrock layer heat capacity is Crock*dz;
conductivity is krock. Soil–rock conductance uses distance-weighted resistance.
Dry rock can cool below freezing without creating water or latent heat when
phase stepping is enabled. The ordinary unfrozen heat path retains its warm
bounds for regression. Rock C/k are continuous parameters with tested AD.

For H<N the default hydrologic bottom is **impermeable**. The deeper thermal
bottom still accepts prescribed heat. An explicit soil `bottom` or land/
water-cycle `hydrologic_bottom` can select free drainage or aquifer exchange
where the intended permeability model justifies it. Rock thermal conductivity
does not specify hydraulic permeability. With an aquifer boundary, its declared
`soil_bottom` must match the actual hydrologic interface.

Water and advective heat outputs have H+1 faces; conductive heat has N+1 faces.
Drainage sensible heat leaves the hydrologic control volume directly for the
aquifer. It is not deposited in the first rock layer. The soil and whole-land
energy ledgers include rock storage and preserve this distinction.

## Integrated water-table equilibrium and modified potential

`biogeophys.groundwater.water_table_equilibrium(grid, hydraulics, depth)` ports
`vol_eq` and `zq` from `SoilWaterMovementMod`. It integrates CH retention over
the unsaturated fraction of each layer, adds any saturated fraction and
recovers potential from layer-mean water. It supports a table above, within,
on an interface, or below the hydrologic grid. A deeper table additionally
returns the source equilibrium mean/potential between the soil bottom and
the table. Depth is metres and potentials are mm. The supported source soil
regime requires b>1. log/expm1 evaluate the original power difference stably.
The function reports a profile; it never overwrites prognostic water mass.

Set `equilibrium_water_table=depth` in `richards_step`/`soil_column_step`, or
`equilibrium_flow=True` in `water_cycle_step`/`land_step`, to use source interior
`q = -K * diff(psi-zq) / distance`. The land/water-cycle option takes depth from
its aquifer state. It remains opt-in; ordinary Darcy gravity is the default.
For the below-column aquifer boundary, departure from equilibrium is zero at
the extra midpoint node; the existing harmonic/gap conductivity closure remains
a numerical baseline. Both table depths must agree when supplying them directly.

The equilibrium profile is stationary under impermeable/no-demand boundaries,
and under the matching deep-aquifer departure boundary. Original matrix
linearization, extra aquifer unknown, saturated-zone recharge/storage
redistribution, moving a water table into soil and saturated excess routing
remain unfinished. An oversupplied saturated soil column still fails rather
than discard water. The source interior potential formula alone does not
complete SoilWaterMovement parity or justify shallow-table historical replay.

## Perched/frost-table diagnostics

`perched_water_table(hydro_grid, soil_state_prefix, porosity, table_depth)`
ports the ordinary `SoilHydrologyMod.PerchedWaterTable` routine. It preserves
the source frost-layer selection and 0.9 relative-saturation interpolation,
including the branch when the groundwater table lies above the frost table.
Outputs include source frost/perched depths, a zero-based frozen-layer index,
and `has_frost`, `has_perched`, `valid` flags. Warm columns retain the source's
last-layer depth placeholder; use the presence flags, not depth alone.

For an active nearly flat saturated interpolation (|s2-s1| <= 1e-12), the source
cannot define a stable depth; this port returns valid=False. Other source
cases are checked against compiled Fortran. The diagnostic itself removes no
water. The optional perched-drainage path described below now uses it to
compute and account for lateral liquid removal.

## Reference and validation

```sh
python gpu_ctsm/tools/generate_subsurface_fixture.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/subsurface.py
```

The generator extracts the original equilibrium and perched blocks, compiles
them with minimal arrays in a temporary directory, and records checksums,
revision and compiler. It also extracts bedrock constants from `clm_varcon`.
The source files remain unchanged. Six equilibrium cases cover surface,
straddled-layer, interface and deep-table conditions; four perched cases cover
warm, frozen and above-frost-table branches.

Tests check source parity, zero equilibrium flux, pressure-depth gradients,
rejected storage overflow/inconsistent boundaries, soil/rock heat exchange,
zero rock water, invalid roots/materials, cold dry rock, compiled batches and
soil/land gradients with respect to rock conductivity. The new example runs
48 half-hour FATES radiation/physiology/land steps with four water and six
thermal layers, checking state validity and whole-land budgets before acceptance.
Its grid, forcing and parameters are illustrative; the supplied monthly history
and 15 thermal depths do not determine historical hydrologic/bedrock settings.

## Non-hillslope perched lateral drainage

`biogeophys.perched_drainage.perched_drainage` ports the non-hillslope branch
of local `SoilHydrologyMod.PerchedLateralFlow`. It averages saturated
conductivity across layers between perched and frost tables, applies the
source slope multiplier, then removes liquid top to bottom using CH specific
yield. The frozen layer is excluded. Excess requested drainage is returned
to the flux budget exactly as in the source. If the source yield-based removal
exceeds actual liquid storage, the proposal is invalid; it is not clipped.

The source handles water only. The port additionally exports outgoing liquid
sensible enthalpy at each donor layer's temperature. Soil temperature and ice
remain unchanged by this removal. All proposals require `valid=True`.

Pass `PerchedDrainageParameters(slope_degrees, baseflow_scalar,
minimum_specific_yield)` through `perched_parameters` to `water_cycle_step`
or `land_step`. The driver diagnoses the table from the advanced soil state
and applies drainage after soil heat/phase advancement. This is the current
driver splitting convention, not a claim of original host timestep-order
parity. The `soil` output remains the pre-drainage column result;
`state.soil` is the final drained store, and `perched` records removals.
`runoff` includes surface and perched drainage. Land heat accounting uses
their separate donor temperatures.

`tools/generate_perched_drainage_fixture.py` extracts and compiles the local
Fortran branch. Six cases exercise ordinary, yield-limited, zero-slope,
absent-table, interface-table and surface-table drainage. Tests also check
piecewise gradients, batches, invalid funding and coupled land water/enthalpy.
This does not implement hillslope intercolumn flow or saturated-zone aquifer
redistribution. Explicit slope/baseflow parameters remain necessary; no
historical parameter mapping is inferred.

MacBook CPU validation after this increment: the full suite completed with
153 passing tests in 130.34 seconds using
`PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -c pyproject.toml tests -q`.
This establishes the covered component and short coupled checks; it does not
establish full spin-up or historical monthly-output agreement.

## Saturation excess and surface return

Pass `saturation_excess=True` to `soil_column_step`, `water_cycle_step` or
`land_step` to enable conservative excess-water routing. The default remains
the previous rejection path. The Richards root then allows a raw oversaturated
proposal while retaining the mass-residual and input-validity checks. Its
`water.liquid` is a pre-redistribution proposal, not the final physical store.
Convergence of that root alone does not validate the whole step.

`biogeophys.saturation.redistribute_saturation` applies the local
`SoilWaterMovementMod` bottom-up excess-liquid rule. Liquid pore capacity
excludes ice volume. The top layer exports excess to an explicit surface
store rather than hiding pond water inside soil. The `saturation` output
records every upward water/enthalpy transfer and the surface export.
The source fixture checks the original interior water rule before top export.

For the heat extension, each recipient mixes incoming water with its current
bulk enthalpy, then exports excess at its mixed temperature. Ice stays fixed
during this routing; heat/phase equilibrium follows. These operations conserve
water and enthalpy but do not reproduce the original host thermal ordering.
Phase-induced ice-volume expansion can still invalidate the proposal.

The water-cycle driver mixes the returned water into the remaining pond and
routes any overflow to runoff. It does not reinfiltrate that water during the
same step. `surface` records the first precipitation/evaporation/infiltration
routing; `saturation_surface` records the subsequent surface return;
`state.surface` contains the final store. Total `runoff` includes both surface
routes and any perched drainage. The land energy ledger accounts for their
separate donor temperatures. Newly formed ponds take over surface exchange
on the next timestep, consistent with the existing surface-transition split.
Subfreezing surface return requires `pond_freezing=True`; the default liquid-only path rejects it.

Fresh compiled source cases cover no excess, partial upward filling, full
overflow and capacity boundaries. Independent heat-ledger, batch, gradient,
saturated-column, hydrologic-prefix/bedrock and coupled rain/runoff tests
complement them. The hydraulic closure still caps CH suction at saturation;
this increment is not a saturated pressure solve, an extra aquifer unknown,
or a prognostic groundwater table within the soil.

After the saturation-excess increment, the full MacBook CPU suite completed
with 162 passing tests in 138.64 seconds using the same command above.
Full-model initialization, historical replay and long-run gradients remain
outside this validation evidence.

## Groundwater recharge and table-position source kernels

`biogeophys.recharge.groundwater_recharge` ports the local
`SoilWaterMovementMod.compute_qcharge` for CH retention. It accepts liquid
volume, matric potential and ice impedance from a flow proposal. For a table
inside soil it uses conductivity in the containing layer and head in the
layer above, with the source top-layer denominator and +/-10 mm per timestep
limit. For a deeper table it preserves the caller's solved bottom recharge.
The top denominator preserves the source's unkinded `1.e-3` literal promoted
from binary32; replacing it with a binary64 decimal changes source parity.

`advance_water_table` ports the pre-baseflow QCHARGE section of
`SoilHydrologyMod.WaterTable`. Source yield is recomputed as the table crosses
layers. For a table initially within soil, aquifer-water change is zero:
recharge represents redistribution already present in the soil solution.
For a table initially below soil, recharge also changes aquifer storage.
This is a table-position update, not a complete water/heat transaction.

The local source can leave positive recharge after reaching the surface, or
negative recharge after reaching the soil bottom. Its negative-recharge
branch tests `qcharge_tot > 0` after the downward loop, so a remaining negative
amount does not advance the table farther. The port preserves the source
depth, exposes `unresolved_recharge`, and returns invalid for these cases in the default standalone strict mode.
The coupled source mode described below accepts source boundary updates
subject to independent physical storage and heat checks.

These kernels now participate in the coupled moving-table path described
below. Updating the legacy aquifer bucket with within-soil qcharge would
double-count water; the new path instead distinguishes bottom exchange from
internal recharge.

`tools/generate_recharge_fixture.py` compiles extracted source blocks and the
CH conductivity expression, recording checksums of all three source files.
Seventeen new tests cover source parity, layer crossings, deep flux
passthrough, recharge caps, unresolved boundary transfers, batching and
finite-difference gradients. The targeted recharge, groundwater, saturation
and perched-drainage suites passed together: 47 tests in 14.49 seconds on
the MacBook CPU. This run did not repeat the full suite.

## Saturated-zone baseflow staging

`biogeophys.saturated_baseflow.saturated_baseflow` ports the non-VIC
`SoilHydrologyMod.Drainage` RSUB_TOP branch. For a table within soil, it removes
liquid layer by layer using CH specific yield and lowers the table. Remaining
drainage comes from the deep aquifer. For a table initially below soil, drainage
comes entirely from that aquifer; storage above the explicitly supplied
`aquifer_water_baseline` then returns to the bottom soil layer. The baseline is
a model configuration parameter, not an inferred historical initial state.

Outgoing heat follows liquid at each donor's temperature. Returned aquifer
water mixes with the receiving soil layer's bulk heat capacity; ice mass stays
fixed in this stage. Whole soil-plus-aquifer water and enthalpy residuals are
reported. Unfunded removal is invalid rather than silently reduced. The source
clips depth to 0–80 m; the port returns that source depth but flags a proposal
whose unclipped depth lies outside this range.

A source-valid baseline return may exceed bottom-layer pore capacity.
`requires_redistribution` identifies this staging result; the caller must
subsequently run saturation redistribution and phase checks. It must not
accept the intermediate soil state as a finished physical timestep. The
tests compose this transfer with the existing saturation kernel and verify
the combined outgoing-heat and surface-export ledger.

`topographic_baseflow` implements the source non-VIC rate: depth-mean ice
impedance, slope dependence and exponential table-depth decay. Its averaging
starts in the layer above the table-containing layer, following the host
index convention. VIC and hillslope alternatives are not included.

Six compiled cases from `tools/generate_baseflow_fixture.py` compare soil
liquid, aquifer water and table depth for within-soil removal, descent below
soil, deep drainage, baseline overflow, an interface table and zero flow.
Tests also cover donor enthalpy, batches, gradients, insufficient water,
supercooled liquid/fixed ice and redistribution after baseline return.
This component now participates in the coupled moving-table path below.
The moisture-form water-table boundary sets bottom flux to zero for an
in-soil table; recharge diagnosis and staged drainage use that same boundary.

## Coupled moving-table groundwater path

The recharge and baseflow components above are now connected through
`driver.groundwater.groundwater_step`. Pass
`GroundwaterParameters(slope_degrees, decay_depth, minimum_specific_yield,
aquifer_water_baseline, ice_exponent=6.)` as `groundwater_parameters` to
`water_cycle_step` or `land_step`. This selects the new path, enables excess
routing and uses that parameter object's shared ice exponent. The older
`groundwater` boolean and `aquifer_parameters` retain their previous behavior
when the new parameter object is absent.

The source moisture-form moving-table boundary sets bottom flow to zero for
a table within soil. For a deeper table it uses bottom-node conductivity and
the source zero-pressure water-table head. Interior conductivity uses the
source average of clipped node saturations for this path. The existing
backward-Euler nonlinear mass solve remains; this is not a port of the host
adaptive solver/iteration sequence. Mixing this boundary with the optional
equilibrium modified-potential path is rejected.

After soil advancement, recharge updates the table; only bottom boundary
exchange adds/removes aquifer water and heat. Source saturated baseflow then
draws from soil and/or aquifer. Its baseline return is mixed into bottom soil,
redistributed upward if necessary, and sent to pond/runoff. A final local
enthalpy inversion restores the selected soil phase equilibrium. Pore
expansion remains a validity check. This is an explicit split-step ordering;
it does not establish original host-order parity. Optional perched drainage
currently follows groundwater baseflow in this driver.

`water.aquifer` is a `GroundwaterStep` on this path and retains `state`,
`baseflow`, `water_residual`, `energy_residual` and `valid`. It additionally
reports recharge, table and drainage results, soil state, baseflow enthalpy
flux and surface returns. `water.state` is the final combined state;
`water.soil` still records the preceding soil-column proposal. The land
ledger uses the reported donor-specific baseflow heat, not a single aquifer
temperature for drainage from soil.

Tests cover shallow/deep tables, aquifer baseline overflow reaching runoff,
mixed-depth batches, frozen soil, whole-land energy and a three-step
water-table gradient checked against finite differences. Source table-boundary updates are now accepted as
described below, with independent physical conservation checks. Full
historical replay has not been validated.

`examples/groundwater.py` runs 48 half-hour synthetic FATES/land steps with
this path on the MacBook. The run completed with a maximum water residual of
1.13e-13 mm and maximum whole-land energy residual of 6.94e-6 W/m2. Its
illustrative table moved from 0.4 to 0.9057 m, with 97.49 mm total baseflow;
these uncalibrated parameters and fluxes are not a reconstruction of BCI.

After coupling groundwater and fixing the legacy aquifer validation guard,
the full MacBook CPU regression suite passed: 192 tests in 176.21 seconds.
The run includes the old paths as well as shallow/deep coupled groundwater,
frozen soil, batches and short-trajectory gradients. It does not certify
unimplemented groundwater crossings or full historical replay.


## Source table-boundary behavior and physical conservation

Review of `WaterTable` followed by `Drainage` showed that the prior deep-to-soil
rejection was an extra port restriction, not required by the source. When the
table starts below soil, all solved bottom recharge goes into aquifer storage,
even if its table-depth update enters soil. `Drainage` then recomputes the
containing layer before removing baseflow. There is no immediate additional
transfer back to soil merely because the table crossed the interface.

`advance_water_table(..., source_boundaries=True)` now preserves that update.
It also preserves the source depth at surface/bottom events with nonzero
`unresolved_recharge`. That field describes a remainder in the source's
table-position calculation, not an unaccounted physical water flux.
Within-soil diagnostic recharge is already represented by the soil solve;
adding or subtracting that remainder from physical stores would count it
again. The standalone default remains strict for callers without a complete
storage ledger. The coupled driver uses source boundary semantics and still
requires its soil/aquifer water and enthalpy balances to pass.

Compiled fixtures now include recharge-driven entry from the deep aquifer
into soil. Tests compare source-mode and strict-mode outputs, retain the
unresolved diagnostics, and check coupled crossing water/heat budgets and a
finite-difference gradient away from the discrete regime boundary. A dry
in-soil case reaching the bottom also confirms that its diagnostic remainder
does not become a second aquifer withdrawal. The targeted recharge and
groundwater-driver suites passed: 26 tests in 16.84 seconds.

This preserves the pinned source's table-position behavior; it does not claim
that the unresolved diagnostic is a corrected physical table-depth model.
The depth cap, insufficient physical storage and unsupported phase states
remain subject to their existing validity checks.


After enabling the source boundary policy, the FATES/land example completed
144 half-hour steps (three days): table depth 0.4 to 1.55149 m, maximum water
residual 1.69e-13 mm, and maximum whole-land energy residual 9.80e-6 W/m2.
Its uncalibrated total baseflow was 228.87 mm. Run it with
`PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/groundwater.py --days 3`.
This tests a sustained transition across the soil bottom with synthetic
inputs; it is not spin-up or historical-output validation. The full suite
was not repeated for this boundary-policy increment.
