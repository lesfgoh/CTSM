# GPU CTSM–FATES: differentiable numerical components

This directory contains standalone JAX components for CTSM–FATES: leaf
thermodynamics, C3/C4 photosynthesis, Ball–Berry/Medlyn stomata, environmental
rates, canopy profiles, cohort/patch aggregation and Norman shortwave radiation.
The leaf CO2 root has an implicit gradient. Radiation and canopy drivers
compose these calculations with explicit failure propagation and gradients
through patch leaf GPP.

Canopy energy solves temperature and humidity either at fixed transfer or
with Monin–Obukhov profile/stability feedback. Host-side forcing/static readers
and explicit atmospheric policies are available. Fixed-topology vegetation
can now evolve carbon, phenology and canopy geometry. Coupled soil/bedrock
heat, liquid/ice, canopy/pond/snow stores,
deep aquifer exchange, optional non-hillslope perched drainage and conservative
saturation-excess return to pond/runoff are present. A coupled moving-table
groundwater baseline handles shallow/deep recharge, source boundary updates
and baseflow. A prescribed-cover fractional driver advances distinct
soil/snow/pond temperatures with one shared soil/groundwater column.
An evolving-cover wrapper connects source snow history and pond-area diagnosis.
A bounded interval controller refines snow/pond transitions and checks
independent water/energy budgets. Exact event-time derivatives, remaining snow
fidelity, vegetation carbon/demography and full cold-start replay remain incomplete. See the
[current implementation plan](docs/implementation_plan.md).

The selected soil and methane stages now share lagged oxygen feedback and
actual respiration/nitrification boundaries, with atomic record selection for
physical stores, clock and daily buffers. See [soil–methane integration](docs/soil_methane.md)
for the component boundaries. The tropical source-phase example now connects
actual adaptive physics, daily vegetation/litter, soil C/N, methane and optics,
including held native patch roots and accepted plant-water transport. A
49-record source window, complete restart continuation and two-record trait
directional AD are tested. Snow-specific remaining work is deferred for the
active tropical target. See [tropical validation](docs/tropical_validation.md)
for measured costs, configurations and limits.

Rematerialized record scans, typed complete-state NPZ checkpoints and atomic
explicit-bound monthly history are available for replay assembly. Selected
[mortality proposals](docs/mortality.md) have native rate/count references and
carbon journals; source seed/population/patch integration, full cold-state
reconstruction and historical nine-cycle replay remain incomplete.

## Setup

Use a Python 3.11+ environment and install `python -m pip install -e './gpu_ctsm[test]'`
from the CTSM root. The validation target is the MacBook Pro using standard
JAX on CPU with FP64. NVIDIA/CUDA is not required. Runtime and memory must be
measured locally before selecting ensemble batch sizes or long-run gradient
checkpoint intervals.

Check the editable install with `python -c 'import gpu_ctsm; print(gpu_ctsm.__file__)'`.
It should resolve to `gpu_ctsm/src/gpu_ctsm/__init__.py` in this checkout.
On macOS, Python skips `.pth` files with the hidden file flag. If the
editable install exists and its `.pth` file is flagged hidden, clear the
flag with `chflags nohidden` on that file in the virtual environment.
If the flag comes back, keep the virtual environment outside the checkout
or run examples from `gpu_ctsm` with `PYTHONPATH="$PWD/src"`.

Enable 64-bit arithmetic before constructing arrays or JIT-compiling kernels:

```python
import jax
jax.config.update("jax_enable_x64", True)
from gpu_ctsm.biogeophys import leaf
```

Run the CPU FP64 tests from the CTSM root:

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true gpu_ctsm/.venv/bin/python -m pytest gpu_ctsm/tests
```

Pytest uses the checkout's `src` directory. Set
`CTSM_PANAMA_MULTIPATCH_DAY=1` and select
`gpu_ctsm/tests/test_panama_multipatch_day.py` to run the longer, archive-backed
Panama check.

The kernels support broadcasted
site or ensemble dimensions. They expect physically valid positive pressures
and conductances; the reference tool fails on nonfinite outputs.

The leaf solver accepts `LeafInputs` and static options for `pathway`
(`c3`/`c4`), `stomatal` (`ball_berry`/`medlyn`), `assimilation` (`net`/`gross`,
gross only with Ball–Berry), and `electron_transport` (`fvcb`/`jb`). It returns
gross and net assimilation, conductance, intracellular CO2, carbon isotope
discrimination, a residual, and a convergence flag. Discard results whose
convergence flag is false. ``rates.py`` computes the upstream FATES gas
constants, temperature responses, respiration, and leaf capacities.

## Reference cases

Export scalar or batched inputs and outputs from the pinned Fortran implementation
as JSON. For example:

```json
{
  "cases": [
    {
      "function": "rubisco_c3",
      "inputs": {
        "vcmax": 80.0,
        "ci_pa": 30.0,
        "oxygen_pa": 21000.0,
        "compensation_pa": 4.0,
        "kc_pa": 40.0,
        "ko_pa": 30000.0
      },
      "expected": 21.2244897959184,
      "rtol": 1e-10,
      "atol": 1e-12
    }
  ]
}
```

Run `python -m gpu_ctsm.reference path/to/cases.json`. Export the active FATES
configuration with each fixture, particularly electron transport and stomatal
options. For `solve_leaf`, provide `LeafInputs` field names as `inputs`, model
choices in `options`, and an `expected` mapping of any subset of `gross`, `net`,
`stomatal_conductance`, `ci`, and `c13_discrimination`. The comparison tool also
checks the convergence flag. For `leaf_biophysical_rates`, put a nested
`params` mapping in `inputs` with fields from `RateParameters`.

To produce a small fixture directly from this checkout, run
`python gpu_ctsm/tools/generate_leaf_fixture.py` and then
`python -m gpu_ctsm.reference gpu_ctsm/fixtures/leaf_reference.json`.
This requires gfortran. The generator compiles copies of the FATES sources in
a temporary directory and records the CTSM and FATES revisions. The checked-in
fixture has been generated and passes the JAX comparison on the local CPU.

Use `python -m gpu_ctsm.benchmark --batch 1024 --repeats 20` to measure the
leaf solve on the installed JAX device. It reports first-call compilation
and synchronized steady execution for forward and backward passes. This is a
leaf-kernel benchmark, not a full-model comparison.

## Layout and next implementation boundary

See [the implementation plan](docs/implementation_plan.md) for package ownership,
ordered slices, cold-start reconstruction and the confirmed nine-cycle spin-up.
Leaf/rate/photosynthesis kernels now live in `gpu_ctsm.biogeophys`; the original
imports remain compatible. `gpu_ctsm.driver.spinup.cheng_cycles()` describes
nine spin-up cycles and the final evaluation cycle; it does not run a model.

`biogeophys.canopy.solve_sunshade` evaluates prescribed leaf inputs with a final
sun/shade axis of length two. `scale_leaf_fluxes_to_cohort` reduces the final
layer axis to carbon fluxes per individual and leaf-area-weighted conductance.
Use the sun/shade convergence flags to reject failed active leaves before
aggregation. Mask inactive slots explicitly; padded capacities must have at
least one slot. Canopy profiles, patch reductions and Norman radiation are available;
a fixed-transfer coupled energy balance is available as described below.

Regenerate the cohort aggregation fixture with
`python gpu_ctsm/tools/generate_canopy_fixture.py` from the checkout root.
This compiles the unchanged extracted FATES routine with a constants/logging
wrapper in a temporary directory. Tests compare its outputs, exercise batched
padding and check gradients. Its isotope weighting excludes the last active
layer; the port defines the source's unassigned single-layer isotope value as
zero. Host boundary conductance and fixed-transfer canopy energy are available.
Atmospheric stability feedback and site-input adapters are also available;
an unfrozen soil-column baseline is available below.

`biogeophys.canopy_profiles.canopy_profiles` uses total LAI to calculate
nitrogen attenuation, Ryan/Atkin leaf respiration and environmental capacities.
`map_canopy_layers` gathers shared canopy/PFT tables into padded cohorts; its
indices are zero-based, and invalid active mappings must be rejected.
`absorbed_par_to_leaf` implements FATES' area threshold and PAR conversion.
The composed `driver.prescribed_canopy.solve_prescribed_canopy` accepts
prescribed radiation, state and capacities, returns layer/cohort/patch fluxes,
and propagates convergence and mapping failures. Patch carbon outputs cover
leaf GPP and leaf dark respiration, not whole-plant respiration or NPP.

Run the complete synthetic example from the CTSM root:

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/prescribed_canopy.py
```

It constructs profiles, maps them to two cohorts, evaluates patch fluxes and
prints the gradient of patch GPP with respect to canopy-top vcmax. These are
synthetic inputs. Regenerate the local Fortran profile and PAR fixture with
`python gpu_ctsm/tools/generate_profile_fixture.py`. The fixture compiles the
original leaf modules and extracted host expressions; it does not establish
historical ELM trajectory parity.

## Norman radiation and canopy coupling

`gpu_ctsm.radiation.norman_radiation` implements the FATES Norman scattering
scheme for VIS/NIR and direct/diffuse streams, including tapering crown areas,
multiple canopy strata/PFTs, ground reflection and canopy snow. It reports the
raw energy-budget residual and the original albedo correction separately.
`apply_shortwave` converts normalized results into absorbed PAR and patch
energy fluxes from explicitly partitioned shortwave in W/m2.

`driver.radiation_canopy.solve_norman_canopy` maps radiation to cohorts and
uses the existing leaf/patch evaluator. Inspect its final `valid` flag before
using outputs. Run the synthetic differentiable example from the CTSM root:

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/radiation_canopy.py
```

Regenerate the radiation reference fixture with
`python gpu_ctsm/tools/generate_radiation_fixture.py`. It compiles the unchanged
extracted `PatchNormanRadiation` routine with minimal data types in a temporary
directory. See [the radiation interface](docs/radiation.md) for units, masks,
input assumptions, validation coverage and remaining coupling work.

## Coupled canopy energy

`biogeophys.aerodynamics` ports host boundary/ground transfer resistances.
`biogeophys.canopy_energy` implements longwave, sensible/latent heat, wet-store
limits and a coupled foliage-temperature/canopy-humidity root with an implicit
gradient. `driver.canopy_energy.solve_energy_canopy` recalculates FATES
physiology at each trial through a callback and propagates failure flags.
The original fixed-transfer driver keeps transfer coefficients prescribed;
the surface-layer driver below solves their atmospheric stability feedback.
Canopy emissivity and soil conditions remain explicit.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/canopy_energy.py
```

The synthetic example runs radiation, profiles, photosynthesis and energy,
updates intercepted water across a day/night pair, and differentiates patch
GPP with respect to canopy-top vcmax. Regenerate the CTSM energy fixtures with
`python gpu_ctsm/tools/generate_energy_fixture.py`. See
[the energy boundary](docs/canopy_energy.md) for units, solver limits, validation
and the remaining atmospheric stability and soil coupling work.

## Surface-layer feedback and site inputs

`biogeophys.surface_layer` ports Monin–Obukhov initialization, momentum/scalar
profiles and ZengWang2007 roughness. `driver.surface_canopy` jointly solves
energy, canopy-air humidity/temperature, stability and convective wind, with
implicit gradients. The fixed-transfer driver remains available for comparison.

`gpu_ctsm.io` reads single-site forcing, surface/domain inputs and the corrected
parameter table. `driver.forcing` converts arrays using explicit clock,
shortwave partition, solar geometry, longwave and CO2 policies. It retains
source metadata and unresolved mappings in a manifest.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/surface_canopy.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/site_forcing.py \
  --manifest gpu_ctsm/data/generated/site_adapter_manifest.json
```

The site example reads actual BCI data and evaluates one record with a
synthetic canopy/prescribed soil. Its illustrative policy choices are recorded;
it does not reproduce the historical experiment. See
[the surface and forcing interfaces](docs/surface_and_forcing.md) for supported
branches, units, time conventions, validation and remaining fidelity work.

## Soil grid and unfrozen column

`biogeophys.soil_grid` constructs legacy/custom soil grids and maps source
properties with explicit depth/extrapolation choices. `io.map_site_soil`
requires a declared KSAT unit interpretation. `state.SoilState` holds layer
T/liquid/ice; `driver.soil_column` advances an unfrozen liquid/thermal column
with root uptake, water enthalpy and conservation diagnostics.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_column.py
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_canopy.py
```

The first example checks soil budgets/gradients over 48 steps. The second
couples synthetic canopy and soil for a day/night cycle. Both require valid
proposals before committing state. These two examples retain the unfrozen
column baseline. See
[the soil interfaces and validation boundary](docs/soil_column.md), including
the distinction between extracted host equations and the new conservative
Darcy/enthalpy discretization. Regenerate references with
`python gpu_ctsm/tools/generate_soil_fixture.py`.


## Water stores, snow and phase change

`state.WaterCycleState` groups soil, intercepted water, pond, bulk snow and
below-column aquifer stores. `driver.water_cycle.water_cycle_step` routes
precipitation through interception, snow, infiltration/runoff, soil and aquifer
with a whole-system water ledger and propagated validity flags. The optional
`phase_change_model='clapp_hornberger'` soil path includes supercooled liquid,
ice impedance and latent heat; `'isothermal'` uses a freezing plateau.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/hydrologic_cycle.py
python gpu_ctsm/tools/generate_hydrology_fixture.py
```

The example checks 48 rainfall/drydown steps and a cold snow/soil step. Heat and
ET are prescribed in that component driver; the coupled land driver below
calculates them. Pond routing, phase equilibrium and bulk snow are
explicit conservative baseline choices; full host snow and within-soil
saturated redistribution remain future work. See
[hydrology interfaces and validation](docs/hydrology_and_phase.md).


## Coupled land energy and fuller snow/groundwater

`driver.land.land_step` calculates canopy/ground energy and ET while routing
water, and checks a whole-land modeled enthalpy ledger. FATES physiology
receives evolving root stress. It supports fixed transfer or a joint atmospheric
stability callback, saturated snow/pond humidity, store-limited vapor fluxes,
implicit ground temperature and signed capillary exchange with a deep aquifer.

`state.SnowLayers` enables conservative split/merge, internal snow conduction,
refreezing/percolation, sublimation/frost and source Anderson compaction.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/land.py
```

The example runs 48 synthetic FATES canopy/land steps and a cold multilayer
snow/frozen-soil case. See [coupled land contracts and validation](docs/coupled_land.md)
for energy assumptions, topology gradients and remaining groundwater/surface
routing branches and snow-aging work. GPU throughput remains unmeasured.


## Thermal bedrock and source groundwater profiles

Use `hydrologic_layers=H` to keep water/roots in a prefix while conducting
heat through deeper dry rock. Local bedrock defaults are C=2e6 J/m³/K and
k=3 W/m/K; material gradients and soil/land budgets are tested. The split
column defaults to an impermeable water bottom.

`biogeophys.groundwater` ports source integrated water-table equilibrium and
perched/frost-table diagnostics. `equilibrium_flow=True` opts the land driver
into the source interior modified-potential flux. Coupled moving-table and
perched-drainage baselines now build on these kernels; hillslope exchange and
remaining host-solver parity are unfinished.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/subsurface.py
python gpu_ctsm/tools/generate_subsurface_fixture.py
```

See [subsurface contracts](docs/subsurface.md) and the
[remaining-work assessment](docs/implementation_plan.md#progress-and-remaining-work).
The physics prototype is working; carbon/demography, executable historical
spin-up/evaluation, and long-run GPU/gradient validation remain major stages.


## Evolving cover and transition substeps

`driver.evolving_land` carries snow history and diagnoses snow/pond overlap.
It supports positive-area unresolved snow, source depth activation and
whole-pack collapse with conservative soil/surface transfers.
`driver.evolving_interval` refines changed surface states within an external
forcing interval, using bounded retries, shared batch time grids and explicit
failed/exhausted transaction flags. Accepted physics supports conditional
gradients with rematerialization; event-time derivatives remain separate.

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/unresolved_snow.py --collapse --substeps
```

The example runs 16 illustrative FATES forcing records through collapse,
persistence and thaw. See [interval contracts and validation](docs/evolving_intervals.md)
for forcing callbacks, event traces, independent budgets, finite transition
resolution, near-freezing phase precision and the remaining fidelity limits.

## Fixed-topology carbon accounting

`biogeochem/respiration.py` computes source storage throttling, nonleaf
maintenance and fixation costs. `state/carbon.py` holds explicit per-individual
daily buffers; `biogeochem/carbon_balance.py` accumulates accepted fluxes and
computes growth respiration and pre-allocation NPP. `biogeochem/allocation.py`
now includes source phase-one repair/storage and phase-two target replenishment.
Height, leaf/root/storage and woody/sapwood/structural targets, maintenance
turnover, leaf aging and diameter correction advance explicit organ pools.
`biogeochem/growth.py` adds source Euler stature growth and reproduction.
Source crown/LAI/SAI geometry now feeds a multi-day radiation/photosynthesis
trajectory. A short coupled land heat/water baseline now exists; general phenological
losses and demographic dynamics remain to be ported.

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_carbon_fixture.py
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_vegetation_fixture.py
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_woody_fixture.py
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_growth_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/carbon_day.py --gradient
```

The synthetic day integrates 48 forcing intervals/96 accepted land substeps
and checks a GPP trait gradient against finite differences. Additional rates
use `IntervalProposal.rates` and `rate_template`; rejected trials never add
to their integrals. The daily organ stage exports litter and retains any uncommitted
carbon explicitly. See [carbon accounting](docs/carbon_accounting.md),
[allometry, turnover and staged allocation](docs/vegetation_allocation.md),
and [stature growth/reproduction](docs/stature_growth.md).


## Vegetation-to-canopy feedback

`biogeophys/vegetation_geometry.py` maps evolving pools and diameter into
source crown area, height, LAI/SAI and exposed vegetation profiles.
`driver/vegetation_canopy.py` evaluates radiation/photosynthesis on that
geometry with actual cohort footprints and normalized radiative weights.
Bare/vegetated shortwave mixing has an explicit patch-area boundary.

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_geometry_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetation_feedback.py --gradient
```

The two-day example checks carbon conservation and a trait gradient through
allocation and next-day geometry feedback. It prescribes temperature/humidity;
land energy/water coupling and general canopy topology remain unfinished.
See [vegetation feedback contracts](docs/vegetation_feedback.md).


## Coupled vegetation and land

`driver/vegetated_land.py` prepares current plant geometry for the existing
land heat/water root. Radiation is cached outside trial physiology; a
bare/vegetated mosaic tracks canopy fluxes and stores on explicit area bases.

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --gradient
```

The two-day example carries plant and land states across midnight and checks
whole-trajectory carbon, water, heat and a Vcmax derivative through both days.
It uses fixed cohorts/phenology, neutral atmospheric profiles and synthetic
warm forcing. Dynamic canopy structure, demographic/soil processes and full
cold-start spin-up remain unfinished. See [coupled boundary contracts](docs/vegetated_land.md).


## PFT-specific roots

`biogeophys/root_profiles.py` adds source beta/midpoint-exponential/
two-exponential profiles, per-PFT stress and lagged conductance-weighted
uptake. The land path supplies cohort-specific stress and consumes processed
uptake once. Explicit interval memory preserves the conductance lag across
accepted substeps; root maintenance uses anatomical profiles.

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_root_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --gradient
```

See [root and PFT contracts](docs/pft_roots.md).

## Shared PFT radiative columns

`biogeophys/canopy_aggregation.py` assembles source tapered profiles from
cohorts sharing a PFT. The vegetation/land driver accepts `cohort_pft` and
maps the resulting radiation/profiles back to each cohort's own leaf-layer
prefix. Single-leaf-age rate ownership follows source traversal order.
See [canopy aggregation](docs/canopy_aggregation.md) for source fixtures,
gradient checks and the remaining topology/cold-optics boundaries.
Wider vegetation processes and full cold-start replay remain unfinished.

## Multiple canopy strata

The evolving canopy/land path accepts fixed `cohort_stratum` IDs and a static
`strata` count, with source-ordered above-canopy LAI feedback and host weights.

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --two-strata
```

See [stratified canopy contracts](docs/stratified_canopy.md). This remains a
fixed-topology warm example; competition, cold vegetation and historical
spin-up remain unfinished.

## Canopy snow and optical memory

The clocked land example carries intercepted-snow optical diagnostics and a
normalized radiation snapshot across host records, with transactional
rollback and explicit source/strict optical quality policies.

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/cold_vegetated_land.py
```

See [cold canopy optics](docs/cold_canopy_optics.md) for cold-default and
next-step scheduling, quality flags, validation and the remaining host-clock,
ground-snow albedo and full cold-start boundaries.

Ordinary-soil moisture/color albedo, explicit snow-RT blending, per-surface
ground absorption and source coupler scheduling are described in
[ground optics](docs/ground_optics.md). A coupled demonstration is available:

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/cold_vegetated_land.py --ground-optics
```

Its snow spectra remain prescribed. The standalone JAX five-band SNICAR
solver, optical mixing and grain aging now match compiled source cases;
source cached-factor redistribution and explicit snow-layer/soil heat inputs
are coupled into the fractional land solve. The evolving driver applies held
SNICAR forcing after cover/activation, with explicit optical and thermal
budgets. See [SNICAR status](docs/snicar.md) for
interfaces, source comparisons and coupled budget/gradient checks.

The explicit `source_fractional_land_step` path preserves thermal snow layers,
then applies source removal/merge/divide, thermal receipts and runoff journals.
It feeds measured heat-stage refreezing into grain/SNICAR proposals and the
atomic land/memory/optics commit. See [SNICAR integration](docs/snicar.md) for
contracts and tests. The vegetation example's optional
`integrate_with_clock(...,source_snow=SnowRecordParameters(...))` selects this
path, combines accepted carbon/snow/SW rates, and atomically commits land,
lagged vegetation memory, grain memory and held/refreshed optics. Its source
mode requires initialized `SnowLayers`/snow memory, a SNICAR clock and explicit
parameters; the CLI above retains its prescribed spectra. The separate
`advance_clocked_day` API adds atomic daily carbon accumulation, staged
allocation and independent whole-day journals. Full historical replay,
thermal-order equivalence and
aerosol hydrology remain open.

Optional carbon-only grazing follows the source daily budget/turnover order
and retains leaf loss, litter return and atmospheric carbon receipts in the
allocation audit. The clocked day accepts explicit `GrazingInputs`; parameter
mapping and soil decomposition remain required; the environmental host's
litter extension now routes the grazed return with other tissue losses. See
[source herbivory](docs/herbivory.md) for compiled references and validation.

Prescribed phenological drop/flush operations now conserve storage transfers
and join maintenance turnover in `stage.total_litter`. The clocked day
accepts explicit operations and physiological status flags. Source cohort leaf-on/off
decisions and persistent status/elongation now drive allocation targets;
see [cohort phenology](docs/cohort_phenology.md) and
[phenology fluxes](docs/phenology_fluxes.md) for contracts and source checks.

Source ten-day site temperature/moisture memories and phenology cold defaults
are now available, with exact root/temperature gates and calendar offsets.
Cold/drought transitions and site/PFT-to-cohort proposals now match compiled
source cases, with conditional AD through histories into leaf carbon.
Source fixed-window patch temperature summaries now update once per accepted
host record. `examples/environmental_day.py` composes the single-patch site/
cohort daily transition with physical and optical state, preparing midnight
next-step optics after dynamics and restoring the entire checkpoint on failure.
A coupled 48-record test covers shedding, post-dynamics geometry and independent
carbon/water/heat/shortwave journals. This remains a synthetic experiment;
full initialization, soil decomposition, seed/mortality routing, demography and historical replay
remain unfinished. See [site phenology](docs/site_phenology.md) and
[running summaries and daily ordering](docs/running_summary.md).

Living-tissue losses and grazed litter return now route into persistent
fragmenting leaf/root/CWD pools, with source fuel-size/chemical/root
partitioning and delayed fragmentation. An explicit soil carbon boundary
maps patch areas and decomposition layers and retains the required units.
The environmental day commits these pools and held flux together with its
other state. Soil decomposition itself remains unfinished; see
[litter and soil boundary](docs/litter.md) for contracts and compiled checks.
The HLM soil water-potential producer and selected vertical decomposition
environmental scalars now have compiled source checks and conditional gradients;
see [decomposition scalars](docs/decomposition_scalars.md). Selected CENTURY
carbon-cascade/rate/source-increment proposals now have compiled checks and
conditional AD; see [decomposition](docs/decomposition.md). Potential nitrogen
demand, ordinary/split-N competition and reaction source updates also have
compiled references and C/N gradient/mass checks; see
[soil nitrogen](docs/decomposition_nitrogen.md). Gas potentials now have full
source-body references and connect to the selected reaction pipeline; see
[nitrification](docs/nitrification.md) and [soil reactions](docs/soil_reactions.md).
Concurrent organic C/N transport now has compiled source checks and an atomic
reaction–transport stage with separate physical and numerical exchange journals;
see [organic transport](docs/organic_transport.md). Default nitrate leaching,
linked C/N precision control and an atomic soil checkpoint with persistent
truncation sinks are now implemented; see [soil checkpoint](docs/soil_biogeochemistry.md).
Optional fast nitrate movement, methane/O2 evolution and full host state updates
remain unfinished.

Methane oxidation demand and selected vertical FATES production now match
compiled source cases. Vertical redox memory, connected soil-to-production
gradients and O2 demand units also have checks; see
[methane and oxygen](docs/methane.md). Aerenchyma, transpiration, patch methane
caps and non-lake ebullition now have native source references and AD checks.
Two-resource gas competition, bubble routing and virtual surface-layer
oxidation/resizing now have compiled source checks and connected mass journals.
Gas phase partition, soil/surface diffusivity and snow/legacy-pond resistance
now match compiled source blocks. The gas diffusion matrix/solve, source
concentration safeguards and atomic single-zone updates now have native
references, whole-zone journals and repeated-step AD checks. Two-zone updates
now preserve source inundation remapping, conductance handoff and atomic rollback.
Gas annual history, source cold gas fields and lagged oxygen diagnostics now
commit with both zones. Full land cold initialization and host integration
remain unfinished.

Methane water-table and TWS-inundation producers now have compiled references.
The pinned TWS stream has native ESMF site weights and validated raw-coefficient
I/O; see [hydrologic gas boundaries](docs/methane_hydrology.md). Selected full-store
water inventory and prior-record TWS feedback now have native checks and
atomic gas/TWS updates; see [water storage](docs/water_storage.md). Full accepted
host scheduling remains unfinished.
