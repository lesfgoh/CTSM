# Evolving vegetation coupled to land heat and water

`driver.vegetated_land` prepares current plant geometry and physiology for
`fractional_land_step` / `evolving_land_step`. The canopy energy root now
recomputes physiology at its trial temperature, canopy-air humidity, leaf
boundary resistance and soil stress. A two-day example carries both plant
and land state across midnight, applies the three carbon-allocation phases,
and feeds the new geometry back into the next physical day.

The example's optional `source_snow=SnowRecordParameters(...)` record path
uses source layer topology, held SNICAR forcing after cover/activation and
once-per-record grain/RT preparation. Its accepted rate tree has `.carbon`,
`.snow` and `.shortwave` fields. Optical/thermal absorption and their signed
area exchange are retained separately. `integrate_with_clock` commits land,
lagged vegetation memory, grain memory and the held/refreshed optical clock
atomically. Callers must check `committed` before accumulating `.carbon`.
This path requires initialized layered snow memory, a fixed-capacity SNICAR
clock and CH phase; it does not initialize a site or add vegetation dynamics.
`advance_clocked_day` now composes these records with atomic carbon-buffer
accumulation and source-ordered staged daily allocation. It requires explicit
current/next forcing records and `doalb` decisions. Duplicate/reordered,
uncommitted, invalid-carbon and midnight-crossing packets are rejected;
failure stops later physical proposals. Independent whole-day carbon,
water/enthalpy and optical/thermal SW journals gate the final external
land/plant/clock commit. The audit retains the completed (or failed-prefix)
buffer and all litter/pending-carbon receipts. Retain those receipts before
initializing another day. The original CLI still selects its unclocked path.
See [snicar.md](snicar.md) for configuration, evidence and remaining work.

## Source boundary and area convention

The relevant local authorities are `EDCanopyStructureMod:update_hlm_dynamics`,
`src/utils/clmfates_interfaceMod.F90` (canopy area to patch weights),
`BiogeophysPreFluxCalcsMod` (effective canopy emissivity), and the existing
canopy/ground flux routines. The selected topology has prescribed stratum IDs.
Cohorts may share a PFT/optical column through source tapered aggregation;
see [canopy_aggregation.md](canopy_aggregation.md) and
[stratified_canopy.md](stratified_canopy.md).

`vegetation_boundary_properties` uses crown-footprint weights for roughness
and displacement, total LAI+SAI times crown area for characteristic leaf
width, and the tallest active cohort for canopy height. The source bottom
height is `max(0,min(0.2,htop-1))` m. The host attenuation is
`emv = 1-exp(-(exposed_LAI+exposed_SAI))`, evaluated stably with `expm1`.

`prepare_vegetated_land` constructs the existing Zeng–Wang roughness and
surface-profile kernels from these outputs. Current atmospheric stability
is explicitly prescribed by `VegetationExchangeParameters.zeta` (neutral
zero in the example). The source forcing-height temperature adjustment is
applied separately for bare and vegetated surfaces. The optional joint
atmospheric-stability root is not selected by this preparation path.

Geometry and Norman radiation are computed once outside the thermal root by
`prepare_vegetation_radiation`. `vegetation_physiology` then recomputes only
profiles, gas constants, respiration and leaf fluxes at trial conditions.
The original `vegetation_canopy` convenience API composes these two stages.
The graph retains derivatives through cached geometry/radiation parameters.

## Shared column, bare/vegetated surface mosaic

`CanopyMosaic` supplies the vegetated fraction, direct-atmosphere bare-ground
transfer, bare soil/snow/pond absorbed shortwave, and optional separate bare
air temperature. It is optional; `mosaic=None` preserves the earlier fully
vegetated path. Supported mosaic fractions satisfy `0 < f <= 1`. Complete
loss of canopy needs a separate bare-surface transition, including ownership
of any remaining canopy stores; this path rejects that boundary explicitly.

All prognostic water/enthalpy stores use **column area**. Canopy energy and
its diagnostic fluxes use **vegetated area**. Interception evaluates the
source local vegetation equations on stores divided by f, then returns
column stores/fluxes and adds precipitation bypass over 1-f. Wet/dry/snow
fractions remain local surface diagnostics. This scaling changes neither
water mass nor snow latent energy when geometry/cover changes. Source
precipitation-gated capacity release remains intact; a separate structural
unloading policy has not been added.

The canopy root receives local intercepted stores and local shortwave. Its
precipitation/source heat is converted from column to vegetated area. Canopy
evaporation, transpiration, sensible heat, latent heat and longwave enter
column ledgers multiplied by f once. Root-water sensible enthalpy follows
the corresponding column transpiration. Returned `canopy.energy.water` is a
local diagnostic; committed `state.canopy` remains a column store.

Bare ground exchanges heat/vapor directly with the forcing atmosphere and
has zero canopy longwave attenuation. Vegetated ground exchanges with the
solved canopy air and canopy radiation. Fluxes from the two surfaces mix by
f and 1-f over each existing soil/snow/pond tile; those tiles then integrate
on column area and advance the shared soil/groundwater column. Their existing
water supply caps remain conservative under this convex mixture.

`FractionalLandOutput.canopy_fraction` exposes the diagnostic area basis.
`interval_proposal` uses it to convert canopy vapor losses to column units;
its independent interval audit detects an omitted or duplicate area factor.
The example's first failed attempt caught exactly that missing factor in the
adapter, which is now corrected and covered by the real FATES interval test.
Failed proposals remain uncommittable.

The physical splitting remains the documented joint-root/conservative
baseline, with source constitutive kernels and explicit area conversion.
Original host time-order/solver parity and all historical parameter recipes
have not been established. Current preparation uses a shared configured
ground albedo for all three surface types and, in the original warm example, no intercepted-snow optical
scattering. Snow radiative aging and general patch/topology mapping remain
separate work.

## Verification

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --gradient
```

The two-day synthetic warm case uses 48 forcing intervals per day and 192
accepted physical advances in total. It solves canopy temperature/humidity
and soil/surface heat/water; temperature and humidity are no longer prescribed
physiology inputs. Phenology, cohort identity and plant density stay fixed.

| Quantity | Result |
| --- | --- |
| Daily GPP, kgC/m2 patch | approximately 0.00175665, 0.00175335 |
| Final cohort diameters, cm | approximately 10.00815656, 15.00419886 |
| Final top-soil temperature, K | 295.272893912557 |
| Whole-trajectory carbon residual, kgC/individual | 2.400857290751901e-15 |
| Maximum interval water residual, mm | 2.0894397323445446e-13 |
| Maximum interval energy residual, W/m2 | 2.2993490508977427e-6 |
| Whole-trajectory water residual, mm | 6.110667527536862e-13 |
| Whole-trajectory mean energy residual, W/m2 | 9.858454211132118e-8 |
| Final leaf-carbon Vcmax derivative, AD | 1.1435472950777684e-7 |
| Same derivative, central finite difference | 1.142463438089103e-7 |

The gradient differentiates through both physical days, daily allocation,
updated structure and environmental feedback with fixed initial state and
conditional accepted grids. Relative finite-difference difference is about
0.095%, within the configured 0.5% check. Whole-trajectory water/heat audits
sum external fluxes independently and compare against final minus initial
physical stores, including the midnight handoff.

New tests cover local/column interception, three-surface mixed water/heat,
canopy-store scaling, the fully vegetated limit, a cover derivative through
the soil heat root, cached physiology equivalence, structural/attenuation
boundaries and a real FATES interval with independent outer ledgers.

## Remaining work

Source PFT roots/stress and lagged extraction now exist; see
[pft_roots.md](pft_roots.md). Extend canopy aggregation beyond the distinct-column
configuration. Test cold/snow/pond transitions with evolving vegetation and
complete cold/ground-snow optics and the configured stability feedback. The
selected intercepted-snow/clocked example is documented in
[cold_canopy_optics.md](cold_canopy_optics.md). Preserve
explicit transactions at zero/overfull cover, capacity and phenology changes.
Carbon-only source grazing and its litter/atmospheric receipts are available
through optional `grazing` in `advance_clocked_day`; see [herbivory.md](herbivory.md).
Prescribed phenological drop/flush and combined turnover receipts are now
supported; see [phenology_fluxes.md](phenology_fluxes.md). Environmental
phenology/cumulative-date memory remains upstream of the now-ported cohort
leaf-status/elongation controller; see [cohort_phenology.md](cohort_phenology.md).
Litter/soil biogeochemistry, starvation/mortality,
seed dispersal/recruitment and cohort/patch operations remain necessary for
a complete vegetation model. Reconstructed cold initialization, executable
nine-cycle spin-up, monthly history evaluation and measured long-run gradient
memory/runtime still remain. The two-day result does not establish full
CTSM–FATES or historical replay fidelity.


The full JAX CPU FP64 regression suite passed **500 tests in 837.72 s** after
the interval area conversion was corrected. This includes all existing
physics/carbon/geometry regressions and the six new mosaic/land-boundary
checks. The through-two-day gradient and the independently accumulated
whole-trajectory water/heat audits were also run as example checks.
Regression runtime includes compilation/test overhead and is not a model
throughput benchmark or spin-up runtime estimate.


The numbers above describe the preceding shared-root milestone. The current
example now uses distinct PFT profiles and explicit lagged-conductance memory;
its current results are recorded in [pft_roots.md](pft_roots.md).
