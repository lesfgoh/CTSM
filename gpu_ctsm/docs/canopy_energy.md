# Canopy energy and transfer boundary

This slice ports the non-biomass-heat-storage, non-hydraulic CTSM
`CanopyFluxesMod` equations at **fixed surface-layer transfer coefficients**.
It solves foliage temperature and canopy-air humidity while recalculating
FATES physiology. Ground temperature/humidity, intercepted stores, wet fraction,
longwave and atmospheric surface-layer state are explicit inputs.

## Transfer resistances

`biogeophys.aerodynamics.canopy_transfer` accepts effective wind, friction
velocity (`ustar`) and scalar heat/moisture coefficients (`temp1`, `temp2`).
These are the **outputs** of the host surface-layer calculation; wind at the
meteorological observation height alone cannot supply this interface.

It calculates leaf boundary resistance using the FATES patch leaf width and
explicit `cv` parameter, above-canopy heat/vapor resistances, and below-canopy
soil drag. The optional Sakaguchi–Zeng stable-soil correction follows the host.
`litter_resistance` supplies the dry-litter vapor resistance. Parameters such
as `cv`, `a_coef`, `a_exp`, `csoilc`, litter LAI and thickness must be selected
and recorded with the experiment; the historical run settings remain unknown.

CanopyTransfer is held fixed during an energy solve, including the optional
stable-soil correction. A caller may compute it from a prescribed canopy-air
temperature; this does not create a stability feedback inside the root. The alternative [surface-layer driver](surface_and_forcing.md) now couples
Monin–Obukhov profiles, displacement/roughness and stability feedback; this
fixed-transfer API remains useful for component validation.

## Flux equations and store ownership

`CanopyEnergyInputs` contains patch forcing/state. Temperatures are Kelvin,
humidity is kg/kg, pressure Pa, resistance s/m, radiation/heat flux W/m2,
water stores kg/m2 and timestep seconds. All areas and fluxes must use the
same ground-area basis. The radiation adapter reports per vegetated ground;
combine it with bare ground only in a later host coupling layer.

The effective canopy emissivity is an explicit host attenuation/emissivity
input. Ground radiative temperature may be supplied separately for a
fourth-power-weighted mixture of soil/snow/water surface temperatures; by
default it equals the prescribed ground temperature.

The exchange calculation includes:

- canopy–atmosphere–ground sensible heat and moisture conductance networks;
- canopy longwave absorption/emission and ground reflection;
- dry transpiration using the FATES shared sun/shade stomatal resistance;
- wet evaporation limited by intercepted liquid plus snow per timestep;
- full leaf conductance during dew deposition, with no transpiration;
- beta or SL14 soil vapor resistance, with the host dew bypass;
- the host transfer of excess evaporation energy into sensible heat.

Dry area is `(1-fwet)*LAI/(LAI+SAI)` as in CanopyHydrology. The transpiration
switch uses `btran>1e-10`; wet fraction stays fixed throughout this solve.
Unlike dry leaf GPP, nocturnal basal stomatal conductance may allow some
transpiration. Ground vapor conditions and soil supply are prescribed here.

`update_canopy_water` applies the final non-transpirational evaporation once.
Liquid is depleted first above freezing, snow first below freezing; negative
wet evaporation deposits dew/frost in the corresponding phase. Root trials do
not change stores. Proposed stores must be committed only when the coupled
result is valid. There is no interception/drip/throughfall update in this API.

Physical constants are explicit through `EnergyConstants`. Defaults match
local standalone shared constants (5.67e-8 W/m2/K4, 1004.64 J/kg/K and
2.501e6 J/kg); ensure they agree with the selected reference-host configuration.
QSat uses the existing matching saturation polynomial; AD differentiates that
polynomial rather than using the source's separate empirical derivative fit.

## Coupled solution and gradients

`solve_canopy_energy` solves a two-variable root: net radiation minus sensible
and latent heat, and canopy-air humidity minus the conductance-weighted humidity.
The stomatal-resistance callback must recalculate physiology at the trial
foliage temperature and canopy humidity and keep patches independent.

`driver.canopy_energy.solve_energy_canopy` accepts a callback returning
PrescribedCanopyOutput. Compute Norman radiation once outside the callback.
Inside it, update nitrogen/respiration temperature responses, capacities,
kinetic constants, saturation pressure, molar boundary conductance and
photosynthesis. Use the source coupling convention `eair=pressure*qair/0.622`.
The runnable `examples/canopy_energy.py` shows this composition.

Newton steps are clipped to 2 K and 0.002 kg/kg per iteration. Default bounds
are 230–340 K and trial humidity 0–0.1 kg/kg; default cap is 40 iterations.
The energy and humidity tolerances are 1e-5 W/m2 and 1e-9 kg/kg. The solver
reports the number of updates actually taken. Inspect convergence and the
final coupled `valid` flag before accepting fluxes, stores or gradients.

The converged root receives an implicit 2x2 derivative through both temperature
and humidity, including the nested leaf CO2 root. This avoids differentiating
the clipped Newton path. Branch thresholds, phase changes and store-exhaustion
limits are piecewise; gradients are validated away from branch transitions.
Batches are independent patch roots; cross-patch reductions inside a callback
would violate the Jacobian construction.

This solver targets the converged fixed-transfer nonlinear equations. It does
not reproduce the full host's stability loop, temperature-linearized final
fluxes, oscillation damping, thermal-step correction or original iteration
count. Biomass heat storage/separate stem temperature and plant hydraulics
remain outside this slice. Canopy ground humidity/temperature and transfer
state must evolve in later coupling work before it is a land timestep.

## Validation

`tools/generate_energy_fixture.py` compiles extracted original transfer,
longwave, conductance, evaporation-limit and phase-priority store expressions,
plus the original QSat module, in a temporary directory. It uses local shared
kind/constants modules and records source revision/checksum/compwiler metadata.
Point cases cover dry, wet-limited, dew, canopy-snow, drought and SL14 physics,
including the stable-soil switch. Wrapper initializers select the supported
configuration and set the thermal increment to zero for nonlinear fluxes.

Independent reference roots use a finite-difference 2x2 Newton driver around
those Fortran flux expressions. They test the fixed-transfer root, not the
original host stability algorithm. Further tests cover implicit gradients,
initial-guess independence at tighter tolerances, batched roots, heat/moisture
network conservation, water-store conservation, failure flags and the coupled
radiation/profile/leaf/energy example. A synthetic day–night pair updates
intercepted stores between evaluations; this is not historical site replay.

Run from the checkout root:

```sh
python gpu_ctsm/tools/generate_energy_fixture.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/canopy_energy.py
```

Validation runs on CPU. GPU performance and memory, coupled soil trajectories
and historical ELM agreement remain to be established.
Atmospheric stability feedback is available through the separate surface-layer driver.
