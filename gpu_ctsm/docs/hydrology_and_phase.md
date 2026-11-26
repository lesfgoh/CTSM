# Hydrologic stores, snow and equilibrium phase change

The JAX baseline routes precipitation through canopy stores, bulk or layered
snow, a liquid pond, soil and a deep aquifer. This component driver accepts
explicit heat and ET boundary fluxes. The [coupled land driver](coupled_land.md)
now calculates those boundaries and checks whole modeled land energy. Exact
host parity and historical ELM replay remain future work.

## State and contracts

`state.hydrology` defines NamedTuple PyTrees:

| State | Fields and units |
| --- | --- |
| `CanopyWater` | liquid and snow, kg/m² |
| `SurfaceWater` | liquid water kg/m², sensible enthalpy J/m² |
| `SnowState` | bulk total water kg/m², enthalpy J/m², depth m |
| `SnowLayers` | same fields with a fixed trailing layer-slot axis |
| `AquiferState` | water kg/m², water-table depth below surface m, temperature K |
| `WaterCycleState` | soil plus the four stores above |

One kg/m² is one mm of water. Enthalpy references liquid water at 273.15 K;
ice contributes −333700 J/kg plus sensible heat. Soil enthalpy also includes
the dry matrix. Leading axes batch columns; soil layers are trailing. Enable
JAX FP64 for the stated tolerances. `CanopyWater` remains importable from
`biogeophys.canopy_energy` for compatibility.

`driver.water_cycle.water_cycle_step` proposes a complete state and returns
component diagnostics and a final `valid` flag. **Accept the proposal only when
all flags pass.** Failure does not restore inputs or stop a scan; the caller
must reject/stop rather than advance invalid state. The mass residual includes
soil liquid/ice, canopy liquid/snow, pond, snowpack and aquifer. External losses
are canopy wet ET, soil/pond evaporation, snow sublimation, transpiration,
surface runoff and aquifer baseflow. Rates use mm/s. Signed evaporation supports dew; transpiration must
be nonnegative.

`WaterCycleBoundary` takes rain/snow, air T, wind, canopy wet ET, soil
evaporation, transpiration, soil/snow/bottom heat and canopy T. Optional fields
add pond evaporation/heat, snow sublimation and vapor exchange T. Canopy T is
required for nonzero wet ET/dew because the canopy store updater chooses
liquid versus snow using foliage temperature. Heat is nonadvective W/m² and
must already include latent energy losses; soil liquid sensible transport is
accounted for separately. Soil/snow top heat is positive inward; soil bottom
heat is positive downward out of the column.

## Source equations and baseline choices

| Component | Implemented behavior | Fidelity boundary |
| --- | --- | --- |
| `canopy_hydrology` | CLM4/CLM5 interception fractions, capacity overflow, temperature/wind unloading, wet/dry/snow-cover fractions | Explicit exposed LAI/SAI and parameters; no urban, irrigation, tracers or structural-change unloading |
| `surface_water.infiltration_capacity` | Source minimum of first three ice-impeded Ksat values, reduced by saturated fraction | Requires at least three layers; saturated fraction is prescribed |
| `surface_water.route_surface_water` | Mix sensible heat, infiltrate to capacity, retain depression storage, discharge excess runoff | Chosen bucket routing; host microtopographic area/percolation/time-constant scheme remains unported; liquid pond only |
| `phase_change` | Analytic isothermal phase or source Clapeyron/CH supercooled liquid with implicit enthalpy inversion | Equilibrium differs from host lagged phase-adjustment order |
| `soil_phase` | Backward-Euler heat/phase solve with temperature-dependent conductivity and physical capacities | Dry bedrock supported; no capr surface tuning, excess ice or heave |
| `soil_water` | Ice impedance and reduced liquid pore capacity in conservative implicit Darcy flow | Source interior zq option supported; original matrix/saturated redistribution remains unported |
| `snow` / `snow_layers` | Fresh density/Jordan conductivity, bulk or layered heat/phase, refreezing/drainage, vapor and optional Anderson compaction | Geometric split/merge; full snow cover; no SNICAR/grain aging or wind drift |
| `aquifer` | Below-column CH specific yield, recharge-driven depth change and exponential baseflow | Adds explicit supply cap and sensible heat ledger; pressure feedback is supplied by the optional soil boundary; no saturated soil redistribution |

The aquifer must stay below `AquiferParameters.soil_bottom`; crossing that
boundary invalidates the proposal. The driver recharges it from free drainage
at old bottom-soil T, matching the soil upwind enthalpy flux. The standalone
aquifer accepts signed recharge. Set `groundwater=True` to use the CH/Darcy
bottom pressure closure and calculate capillary supply from aquifer back into
soil; the default retains free drainage. Explicit aquifer initialization needs a documented
cold-start policy; example values are illustrative. A static hydrologic prefix
and dry bedrock heat are supported by both drivers; source equilibrium and
perched diagnostics are described in [subsurface.md](subsurface.md).

The default `soil_column_step` remains unfrozen. Select
`phase_change_model='isothermal'` or `'clapp_hornberger'` for frozen soil. Ice
is held fixed during liquid flow, followed by water-enthalpy advection and
heat/phase equilibrium. The sequential split conserves mass and energy but
differs from a monolithic solution. Pore-volume violations from ice expansion
and unmet ET fail explicitly. CH inversion supports 180–350 K and retains
supercooled liquid; completely frozen isothermal layers with zero liquid
capacity may fail the liquid solver.

`soil_surface_conditions` still supports ordinary unfrozen soil only. The new
`land_step` separately calculates snow/pond saturation humidity and trial soil
humidity, solves canopy/ground energy, applies wet ET once and checks a whole
modeled land ledger. Its canopy stores retain snow latent heat with zero
sensible capacity at freezing; see [the coupled contracts](coupled_land.md).
Prescribed-flux component energy residuals alone do not establish global energy.

## Validation and differentiation

Regenerate the reference with:

```sh
python gpu_ctsm/tools/generate_hydrology_fixture.py
```

The generator compiles extracted local Fortran expressions in a temporary
directory. Metadata records revisions, checksums and compiler. Cases cover
interception (including dry-period capacity gating), ice-impeded infiltration,
fresh-snow density, deep-aquifer recharge/baseflow, supercooled liquid and
Anderson overburden compaction.
These validate selected expressions, not an original full host timestep.
Scientific source files remain unmodified.

Tests also check pond/aquifer supply and heat budgets, latent heat through
freeze/melt, implicit CH inversion gradients, frozen-column flow/heat, snow
accumulation/melt/refreezing, compiled batches, invalid-demand propagation and
whole-store rainfall/drydown conservation. A four-step rainfall-to-soil-water
gradient is compared with finite differences. Roots use implicit derivatives.
Bounds, phase switches and capacity thresholds are piecewise differentiable;
derivatives at kinks have no unique physical meaning. Long-run spin-up
gradients remain future work. Layered snow topology is supported with
nondifferentiable activation/count thresholds; mass/enthalpy remapping is
conservative.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/hydrologic_cycle.py
```

The example advances 48 half-hour rainfall/drydown steps and a separate cold
snow/soil step, checking flags before acceptance. Heat and ET are prescribed.
It is independent of the supplied monthly means. NVIDIA execution and
throughput remain unmeasured.
