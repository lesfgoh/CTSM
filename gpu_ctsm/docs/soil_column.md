# Soil grid, thermal and liquid-water baseline

The package now has shared soil grids, explicit source-layer mapping,
Clapp–Hornberger hydraulics, FATES root profiles/stress, soil thermal properties,
heat diffusion and an unfrozen soil-column advance. The canopy coupling example
passes surface heat, evaporation and plant uptake to evolving soil state.
The default column path remains unfrozen. Opt-in equilibrium freeze–thaw and
a separate interception/snow/pond/deep-aquifer driver are documented in
[hydrology_and_phase.md](hydrology_and_phase.md). The [coupled land driver](coupled_land.md) now solves the energy/water
boundaries; full original CTSM process parity remains unfinished.

## Grids and source mapping

`biogeophys.soil_grid.exponential_soil_grid(15)` follows the local
`initVerticalMod` legacy node-based formula. Its centers match the supplied
history's 15 `levgrnd` coordinates within NetCDF storage precision. This
identifies the grid family; it does not prove the historical hydrologic depth
or recover bedrock/aquifer settings.

The surface input convention comes from SoilStateInitTimeConstMod: compute an
extra exponential node below the tenth source node to locate the source
bottom interface. It differs from simply truncating a ten-node model grid.
`surface_input_interfaces(10)` implements that convention explicitly.

`map_layer_properties` maps **intensive properties**, not layer water/carbon
amounts or monthly means. `method='node'` follows host piecewise-constant source
selection at model nodes; `method='overlap'` preserves depth integrals when
source and target domains coincide. Deep extrapolation must be `error` or
`repeat_last`. Coverage is returned before extrapolation. A repeated source
property is not a bedrock parameterization.

`io.map_site_soil` requires explicit depth, method, deep and KSAT-unit choices.
The supplied file labels KSAT `unitless`; the adapter accepts a deliberate
`mm/s` interpretation or an explicit `m/s` conversion and records that choice.
It retains source/target depths and provenance in metadata and leaves ensemble
perturbations unapplied. The unresolved parameter-column/member mappings still
prevent exact ensemble replay.

A fifteen-layer thermal grid and ten source property layers do not determine
historical hydrologic depth. Set `hydrologic_layers=H` explicitly to keep
water/roots in the grid prefix and dry bedrock heat below it. H=N retains the
original all-soil path. See [subsurface.md](subsurface.md) for water versus heat
faces, boundary choices and source bedrock properties.

## State and constitutive equations

`state.SoilState` holds temperature in K and liquid/ice masses in kg/m2 per
layer. Liquid mass is numerically equal to mm water, not volumetric moisture.
Grid depths are metres, hydraulic conductivity is mm/s, suction is negative
mm water, porosity is m3/m3 and Clapp–Hornberger b is dimensionless.

`explicit_soil_state` requires chosen temperature and saturation. It constructs
only an unfrozen soil state; it does not initialize a complete land cold start
or obtain state from monthly history. Soil arrays end in a physical layer axis;
leading axes broadcast over independent columns. The grid is shared/unbatched.

`soil_hydraulics` implements the original CH conductivity/suction equations and
FATES' two-exponential normalized root profile. The finite active depth excludes
the tail below it. Root stress/uptake follows `btran_ed`, including effective
porosity and the source's 271.15 K liquid-activity threshold. The soil stepping
scope is stricter: it accepts only ice-free states at/above 273.15 K.
Positive plant demand with no active roots is returned as unmet demand and
invalidates a column proposal. Extraction is not silently reduced to fit supply.

The soil matric-potential clip (relative saturation 0.01–1 and a configurable
minimum suction) follows the local host forward expressions. AD differentiates
those clipped equations rather than the source's separately coded derivative
approximations. `soil_surface_conditions` ports the ordinary soil Kelvin/QSat
humidity branch, including its executable dew adjustment; snow/water mixing
and urban branches are excluded.

## Heat and water stepping

`soil_thermal.thermal_properties` ports ordinary-soil heat capacity, Farouki
conductivity and distance-weighted interface conduction from SoilThermProp.
The default unfrozen step rejects ice; opt-in phase stepping handles it.
Mineral conductivity is the source `tkmg` factor, already raised to
`(1-porosity)`; solid heat capacity refers to solid volume. Dry bedrock
conductivity/capacity overrides are now supported below the hydrologic prefix.
Texture/organic pedotransfer remains explicit input/configuration work.

`heat_diffusion_step` solves a Crank–Nicolson/implicit tridiagonal heat system
with prescribed surface/bottom fluxes. Physical layer capacities are the
conservative default. Explicit `surface_capr=.34` selects the host's tuned
first-layer numerical capacity; scheme and physical-energy residuals are
reported separately. Positive bottom heat is downward **out** of the column,
opposite to the host's positive-upward `eflx_bot` convention.

`soil_water.richards_step` solves conservative backward-Euler mixed-form
liquid Darcy flow with the local CH constitutive laws and the host's upper-
layer/neighbor-mean conductivity rule. Ordinary gravity is the default; the
source interior `psi-zq` gradient is opt-in. Ice impedance and a deep-table
pressure boundary are supported. Original matrix/extra aquifer unknown,
within-soil saturated redistribution and lateral drainage remain unfinished.
The independently compiled water reference therefore checks this new numerical
discretization, not full SoilWaterMovement parity.

Top input is infiltration **after interception and runoff**, less signed soil
evaporation. Root sinks are separate per-layer demands. Bottom conditions are
explicit free drainage, impermeable, prescribed flux or deep-aquifer pressure.
A split soil/bedrock column defaults to impermeable water flow. There is no hidden
infiltration-capacity/ponding model. A rainfall or extraction demand that cannot
be met fails residual/bounds checks. The caller must reject/retry it or route
surface excess consistently; excess mass is never clipped away and accepted.

The nonlinear water root has an implicit derivative. Trial bounds and line
searches maintain the domain, but acceptance requires layer and column mass
residuals to pass. Dense-backed small-column linear solves are used initially;
GPU-specific tridiagonal optimization awaits measurement.

## Column and canopy coupling

`driver.soil_column.soil_column_step` sequences water flow, first-order upwind
liquid sensible-enthalpy transport and heat diffusion. Including water enthalpy
prevents changing water heat capacity from creating energy. It reports both
water and total-energy residuals. Advective heat accounting is an explicit
conservative design choice, not a claim to reproduce every host heat option.

Surface heat must already include ground shortwave/longwave, sensible heat and
evaporation latent heat. Liquid sensible enthalpy is accounted for separately;
infiltration and possible upward bottom water need explicit temperatures.
Root uptake removes both liquid mass and its sensible enthalpy. Proposed
state must be committed only when `valid` is true.

`biogeophys.soil_surface.ground_exchange` supplies the snow/pond-free host
ground resistance, sensible heat and longwave boundary expressions from
converged canopy conditions. The example passes soil T/q and root stress to
the canopy, then uses its evaporation/transpiration and ground energy flux to
advance the soil. This is sequential coupling, not a simultaneous soil–canopy
nonlinear solve. No rain, interception or runoff is represented in that demo.

## Validation and examples

`tools/generate_soil_fixture.py` compiles extracted original grid, CH, FATES
root/stress, ordinary-soil humidity, thermal properties and snow-free host heat
matrix/RHS blocks. The four-layer heat fixture uses capr=.6 for physical
capacity on that grid and .34 for host tuning. Water-root references use an
independent Fortran finite-difference Newton implementation of the selected
Darcy discretization. Scientific component sources remain unchanged.

Tests cover source parity, the local history grid, property remapping/integrals,
heat and water conservation, hydrostatic equilibrium, gradients, independent
column batches, single layers, root stress/unmet demand and rejected freezing
or impossible flux proposals. A 48-step synthetic soil sequence is tested.
The canopy–soil example additionally completed a synthetic 24-hour day/night
cycle (48 half-hours) with combined water-budget residual below 2e-14 mm.

Run from the checkout root:

```sh
python gpu_ctsm/tools/generate_soil_fixture.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_column.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_canopy.py
```

Tests run on CPU. The historical ELM configuration remains unknown; no monthly
history agreement, GPU throughput or full spin-up reproduction is claimed.
Next are interception/runoff and ponding, soil freeze–thaw/snow, bedrock/aquifer
coupling, full cold-start construction and longer coupled trajectories.
