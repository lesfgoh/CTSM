# GPU CTSM–FATES implementation plan

**Validation target:** The user's current target is the MacBook Pro. NVIDIA and
CUDA are not requirements. Use the local JAX CPU backend in FP64 for source
parity, full trajectories, differentiation and measured runtime/memory.
Accelerator execution is optional and must not delay full-model validation.
The earlier hardware stop is superseded; implementation is active and incomplete.

Updated 2026-11-19. Use JAX with explicit FP64, pure array kernels and static
model switches. Keep NetCDF/xarray and filesystem operations outside compiled
kernels. Optax is reserved for calibration after forward validation.

**Tropical scope (user direction, 2026-11-17):** Snow-specific remaining
implementation and validation are deferred. Historical replay and long-run
acceptance target snow-free tropical configurations. Existing snow kernels
remain available, but snow topology, optical aging and event-derivative work
below are not prerequisites for that target. Warm physical, vegetation,
soil C/N, methane, source clock, cold initialization, demographic and replay
requirements remain active. Do not require a SNICAR receipt merely to
accumulate a snow-free record's carbon and shortwave journals.

Latest broad baseline: **747 tests passed** on CPU FP64 (2026-11-09,
2623.77 seconds, JUnit zero failures/errors/skips). This run predates the
distinct ground-SW budget and evolving cached-forcing increments; their
focused validation is recorded in [snicar.md](snicar.md). It is not evidence
of completed historical replay or a runtime benchmark.

## Experiment definition and reproducibility

Dr Cheng confirmed (reported by the user on 2026-11-03) that the experiment
cold-started and recycled the 2003–2016 meteorology nine times before its final
14-year run. The original restart/configuration artifacts were not archived.
Do not block implementation on obtaining them.

| Phase | Model calendar (365-day) | Meteorology |
| --- | --- | --- |
| Cold initialization | Beginning of 2003, consistent with history bounds | Explicit reconstructed initialization |
| Spin-up | 2003–2128, 126 years | Nine repetitions of 2003–2016 |
| Evaluation | 2129–2142, 14 years | Tenth repetition of 2003–2016 |
| Final checkpoint | 2143-01-01 | End of evaluation |

`driver.spinup.cheng_cycles()` encodes these cycle boundaries. It is a schedule,
not an executable land simulation. Hourly forcing implies 1,103,760 spin-up
records plus 122,640 evaluation records; the numerical land timestep may be
shorter and needs an explicit interpolation policy.

Cold start specifies a procedure, not a complete state. Reconstruct soil
water/ice/temperature, snow, canopy stores, vegetation cohorts/patches/carbon
pools and all model defaults from a pinned reference implementation when those
components are ported. Record every assumption in a versioned configuration.
Never initialize these from monthly mean history or call nine cycles evidence
of equilibrium. Each ensemble member must have its own parameter-dependent
spin-up; checkpoint each member at cycle boundaries and at evaluation start.

Two separate validation goals apply: tight numerical parity with the pinned
local Fortran source, and scientific comparison with the supplied older ELM
history. Unknown historical revisions/defaults, missing longwave construction,
and ambiguous parameter mappings prevent claiming exact historical replay.
Generate fresh boundary fixtures locally as each slice becomes available.

## Package layout and contracts

```text
src/gpu_ctsm/
  biogeophys/       # canopy, soil/rock domains, groundwater, phase and snow kernels
  biogeochem/       # carbon respiration, daily budgets and staged allocation
  radiation/       # Norman scattering and explicit shortwave forcing
  driver/          # forcing, coupled land, canopy/surface and water-cycle advance
  io/              # forcing, surface/domain, parameters and explicit soil mapping
  state/           # explicit land stores and per-cohort daily carbon PyTrees
  leaf.py          # compatibility imports for the original public API
  photosynthesis.py
  rates.py
  reference.py     # existing fixture CLI
  benchmark.py     # existing leaf benchmark CLI
```

Add these packages when their first implementations land, rather than empty
placeholders: `demography/` (patch/cohort dynamics), and
`validation/` (trajectory diagnostics and reference adapters). Extend
`biogeophys/` with saturated-zone redistribution and snow radiative aging;
extend `driver/` with long-run integration, spin-up and monthly accumulation. Move the
existing validation/benchmark CLIs only when necessary, retaining entry points.

Numerical kernels accept arrays/NamedTuple PyTrees and perform no I/O. Leading
axes represent member/site/patch/cohort batches; the trailing axis represents
leaf or soil layers, with sun/shade an extra final axis of length two where
needed. Batch scalars omit layer axes; leaf inputs must explicitly broadcast
onto all physical axes. Use fixed capacities and boolean masks for ragged
vegetation, sanitize inactive payloads before nonlinear operations, and fail
on capacity overflow rather than silently truncate. Masks/topology are not
differentiable. Group PFTs by static model switches. Keep units in public field
docstrings and record provenance with fixtures. Drivers propagate solver
failure flags; a failed active leaf invalidates an aggregate even if finite.

## Ordered implementation slices

1. **Leaf physics — implemented baseline.** C3/C4, Ball–Berry/Medlyn,
   capacity/respiration rates, implicit CO2 gradients and generated local
   Fortran fixtures. Fixed bisection differs from the original iteration path;
   broaden extreme-condition reference coverage before coupling energy.
2. **Prescribed canopy — implemented non-hydraulic baseline.** Sun/shade leaf
   evaluation, total-LAI midpoint nitrogen and Ryan/Atkin respiration profiles,
   temperature/stress-adjusted capacities, zero-based canopy/PFT-to-cohort
   mapping, masked cohort integration and patch reductions. The prescribed
   canopy driver propagates mapping/leaf/patch validity and supports gradients
   from patch leaf GPP to canopy-top traits. Generated Fortran fixtures check
   aggregation, profiles, rates, respiration and absorbed-PAR conversion.
   `examples/prescribed_canopy.py` demonstrates composition. Radiation, leaf
   temperature, LAI profiles and crown structure are still prescribed. Shared
   Norman rates may be calculated once per canopy/PFT group and gathered to
   cohorts; dynamic nutrient and plant-hydraulic paths remain deferred.
3. **Radiation, atmospheric stability and canopy energy — implemented baseline.**
   Norman radiation, canopy/PFT mapping and physiology connect to nonlinear
   temperature–humidity energy closure. The surface-layer path additionally
   solves canopy-air T, zeta and convective wind, updating host similarity
   profiles and resistances. ZengWang2007 roughness and explicit forcing-height
   conventions are supported. Local Fortran expressions validate component
   profiles/initialization/feedback/energy; joint-root residuals, finite
   differences, batching and day/night store budgets are checked. Full original
   iteration-history fallback, Meier roughness, biomass heat storage and plant
   hydraulics remain outside this baseline. Soil and structure are prescribed.

   **Input adapters — implemented.** Optional host NetCDF readers validate the
   2003–2016 no-leap archive and source surface/domain grids. Hourly-to-subhourly
   interpolation conserves precipitation/shortwave integrals. Pure JAX forcing
   preparation requires explicit clock, solar/radiation, longwave and CO2
   policies. A manifest records choices and unresolved hydraulic/parameter
   mappings. The actual-data example successfully drives a synthetic canopy
   for one record; its approximate orbital and illustrative radiation/longwave
   choices are not historical replay. See surface_and_forcing.md.
4. **Soil grid and unfrozen thermal/water baseline — implemented.** Legacy
   exponential grid matches history coordinates; source-layer node/overlap
   remapping requires explicit depth/unit/extrapolation policies. CH retention
   and conductivity, FATES roots/stress, thermal properties, heat diffusion
   and conservative implicit liquid Darcy flow have component/independent
   Fortran checks. SoilState carries layer temperature/liquid/ice; explicit
   soil-only initialization requires chosen T/saturation. A sequential column
   advance accounts for advected water enthalpy and reports mass/energy
   residuals. A synthetic canopy–soil day/night sequence passes ground T/q,
   root stress, transpiration and ground heat with combined water conservation.
   **Hydrologic stores and phase — implemented baseline.** Interception,
   throughfall/drip/unloading, source infiltration capacity and explicit pond/
   runoff route precipitation to soil. Opt-in enthalpy equilibrium supports
   isothermal or CH-supercooled freeze–thaw, ice-impeded flow and latent heat.
   Bulk or padded multilayer snow exchanges heat, refreezes/drains meltwater,
   sublimes/deposits frost and compacts. Geometric split/merge preserves all
   mass/enthalpy. A deep aquifer receives recharge, provides pressure-driven
   capillary supply and releases baseflow with storage/heat accounting. Whole-store mass, subsystem energy, compiled batches
   and short-trajectory gradients are tested. Selected expressions have fresh
   compiled Fortran references; the routing/discretizations are documented
   baseline choices, not full CTSM hydrology parity. See hydrology_and_phase.md.
   **Coupled land physics — implemented baseline.** `driver.land` now solves
   exchange temperature against the advanced soil/pond/snow surface, computes
   evaporation and heat, and calls FATES physiology with current root stress.
   Interception precedes energy and wet ET is applied once. Whole modeled land
   enthalpy includes root/precipitation heat, intercepted-snow latent storage,
   snow/pond vapor and aquifer transport. Fixed-transfer and atmospheric-
   stability callbacks are supported. A 48-step FATES radiation/physiology/land
   example and cold layered-snow case pass budgets. Two-step gradients and
   batches are tested. See coupled_land.md for the zero-canopy-sensible-storage,
   full-snow-cover and split surface-transition assumptions.
   **Subsurface domains and source groundwater formulas — implemented.** A
   static hydrologic prefix carries water/roots while the full thermal column
   includes dry bedrock storage/conduction. Soil and whole-land budgets and
   rock-property gradients pass; rock water and roots are rejected. Source
   integrated CH equilibrium `vol_eq/zq`, opt-in interior modified-potential
   flux and perched/frost-table diagnostics have fresh compiled Fortran
   references. The 48-step FATES example advances four water/six thermal layers.
   See subsurface.md. These complete the depth/bedrock increment and validated
   groundwater building blocks. Original saturated-zone/extra-aquifer storage
   redistribution remains unfinished; diagnostics alone
   do not enable a prognostic table inside soil.
   **Non-hillslope perched drainage — implemented.** The source conductivity,
   yield-limited layer removal and residual drainage adjustment have compiled
   Fortran fixtures. Optional `perched_parameters` connects post-column drainage
   to whole-land runoff and outgoing liquid enthalpy. This does not implement
   hillslope exchange or within-soil groundwater storage redistribution.
   **Saturation excess — implemented.** Optional `saturation_excess=True`
   permits a converged raw Richards proposal above liquid pore capacity,
   redistributes excess bottom-up using the source water rule, and returns
   top excess to the explicit pond/runoff store. A conservative mixed-donor
   enthalpy extension closes column/whole-land energy. Compiled Fortran
   fixtures cover the water rule; coupled saturated rain and gradients are
   checked. This does not provide saturated pressure or a prognostic
   within-soil groundwater table, nor resolve phase-induced pore expansion.
   **Recharge/table source kernels — implemented.**
   `biogeophys.recharge` ports CH `compute_qcharge` and the pre-baseflow
   `WaterTable` update with compiled Fortran fixtures, batches and gradients.
   Within-soil recharge changes table position without duplicating soil water
   in aquifer storage. Standalone strict mode rejects boundary events; the
   coupled source mode preserves source updates and reports unresolved
   table-position recharge separately from physical storage.
   **Saturated baseflow — source kernel implemented.**
   Non-VIC yield-based soil removal, residual aquifer drainage, table lowering
   and deep-aquifer baseline return match compiled source fixtures. Added
   donor-temperature heat accounting and an explicit flag requiring subsequent
   saturation redistribution. The source topographic/ice rate is available.
   **Groundwater driver coupling — implemented baseline.** Explicit
   `GroundwaterParameters` selects the moisture-form moving-table boundary,
   recharge/table update, saturated baseflow, excess-water return and phase
   re-equilibration. Shallow/deep tables, batches, frozen soil, whole-land
   budgets and a three-step gradient are checked. The nonlinear Richards and
   thermal splitting remain documented discretization choices. Recharge-driven
   deep-to-soil crossings now retain source aquifer storage and select drainage
   using the updated table layer. Source-unresolved boundary recharge remains
   diagnostic; acceptance requires independent water and heat budgets.
   **Pond freezing — implemented conservative transfer.** Optional
   `pond_freezing=True` partitions pond enthalpy into liquid and ice, routes
   only liquid through infiltration/runoff, and transfers frozen mass/enthalpy
   to bulk snow or the bottom active snow layer. Source pond-adjustment
   formulas have compiled fixtures. Physical ice heat capacity deliberately
   differs from the source's acknowledged liquid-capacity cooling approximation.
   Coupled freezing and the following snow-covered step pass budgets. Fractional
   surface areas are integrated below; within-step switching remains unfinished.
   **Surface-area kernels — implemented and integrated below.**
   Microtopographic pond-area inversion, source snow/pond overlap adjustment
   and the tiny-pond-to-soil transfer are available. Ten source iterations are
   reproducible; unconverged fractions are flagged, with additional iterations
   available for small ponds. The transfer carries sensible enthalpy. Separate
   area-weighted soil/pond/snow exchange is provided by the fractional driver
   below; the legacy driver retains its full-cover selection.
   **Snow-cover history — source kernel implemented.** Ordinary-soil
   Swenson–Lawrence accumulation, depletion, depth and integrated-snow updates
   have explicit history state and compiled source fixtures. The source extra
   snowfall addition is preserved. Endpoint/capped-history derivatives are
   guarded. The evolving wrapper below couples this covered-area depth
   convention to thermal snow stores and fractional exchange at step boundaries.
   **Fractional canopy/ground exchange — implemented boundary.**
   `GroundTiles` supplies distinct temperatures, humidities, emissivities,
   vapor restrictions and supply caps. Fixed-transfer and atmospheric-stability
   canopy roots mix tile heat/vapor conductances and emissivity-weighted
   fourth-power radiation. Local ground fluxes integrate by area. Single-tile
   parity, atmospheric heat/water closure, inactive masks and gradients are
   checked. The legacy single-cover driver rejects this boundary; the
   fractional advance below constructs it from three evolving temperatures.
   **Fractional land advance — implemented prescribed-cover baseline.**
   `driver.fractional_land` solves soil/snow/pond temperatures together with
   the FATES canopy, advances the shared soil/groundwater column and pond,
   and solves snow over covered area. Mass, enthalpy, depth and fluxes convert
   consistently between local and column area. Separate snow/pond vapor
   temperatures preserve their transport heat. Bulk/layered snow, phase,
   pond freezing, batches, two-step gradients and the single-bare-surface
   limit are checked. A four-step FATES example passes budgets. Fractions
   remain held during each step; the evolving wrapper below supplies cover
   history. Within-step transitions remain required.
   **Evolving cover — implemented ordinary-step wrapper.**
   `driver.evolving_land` applies tiny-pond water/heat transfer, source snowfall
   history/depletion, microtopographic pond area and overlap before the
   fractional advance. It carries drainage history, physical covered depth,
   pond-ice history increments and melt-out resets forward. First snowfall,
   changing cover, bulk/layered packs, batches, repeated-step gradients and
   an eight-step FATES example pass budgets. Fractions remain fixed within
   each step. Zero-area pond ice now uses the unresolved routing below.
   **Unresolved-snow thermal operator — implemented.**
   The optional top-layer snow reservoir contributes source ice heat capacity
   to the CH heat/phase root, melts at freezing and returns meltwater separately
   from soil water. Compiled source capacity/melt expressions, combined
   enthalpy/mass, cold/partial/complete melt, bedrock conduction, batches and
   gradients are checked.
   **Unresolved-snow routing — implemented baseline.** The soil column carries
   separate unresolved snow energy and meltwater. Surface routing returns melt
   to the pond without adding it directly to pore water. Newly frozen pond
   ice can share top-soil temperature without an invented snow fraction;
   state metadata carries this class into subsequent steps. Thaw/melt-out,
   covered activation after snowfall, padded stores, batches and gradients
   pass. A 16-step FATES freeze/persist/thaw example passes ledgers. Full
   event-time accuracy and derivatives remain unfinished; source depth
   activation, pack collapse and bounded transition refinement connect below.
   **Snow representation decisions/transfers — source kernels implemented.**
   Ordinary-soil activation uses area-weighted depth; pack collapse uses the
   source depth/density criteria. Compiled fixtures cover both threshold sides
   and the exact density boundary. Conservative activation/collapse transfers
   retain ice enthalpy, send liquid and its heat to top soil, and expose
   saturation excess instead of clipping. Positive-area unresolved exchange
   and source depth activation are now connected to the evolving driver.
   Whole-pack collapse is integrated below. The source
   air-temperature initialization is distinct from the energy-preserving
   transfer and still needs an explicit energy policy in the coupled event.
   **Positive-area unresolved exchange and activation — implemented baseline.**
   Thin snow can retain positive diagnosed cover while sharing the top-soil
   temperature. Snowfall/frost enter the unresolved ice reservoir; rain
   bypasses it, and signed vapor transports phase enthalpy with a compensating
   shared-soil heat term. Complete vapor depletion leaves no orphan energy.
   The evolving CH driver uses configurable `minimum_layer_depth` (source
   ordinary-soil default 0.010 m) to activate a resolved pack at the source
   area-weighted depth threshold, preserving existing ice enthalpy. Cold empty
   columns also use the threshold for first snowfall. Topology is held during
   the advance; collapse follows it as described below. The source
   air-temperature reset remains separate.
   **Whole-pack collapse — integrated conservative baseline.** The evolving
   CH driver applies the source depth/density rules after snow/soil/pond
   advance. Liquid and its heat enter top soil; ice enters the unresolved
   reservoir. Joint CH phase/pore equilibrium exports liquid with its heat,
   including excess caused by freezing expansion. Snow melt returns to the
   surface separately. Pond freezing, runoff heat, snow-drainage history and
   final unresolved metadata include this transfer. Empty packs reset
   integrated snow history as in the source. Source transfer fixtures,
   saturated frozen cases, batches and coupled following steps are checked.
   This equilibrium extension does not reproduce the original host ordering
   or solve general phase-expansion routing throughout the soil column.
   **Transition refinement — implemented bounded baseline.**
   `driver.evolving_interval` retries changed snow/pond presence, representation
   and zero-area proposals on shorter steps and re-diagnoses cover between
   accepted advances. Shared batch grids, independent interval ledgers,
   rejected/failed/capacity-exhausted transactions and checkpointed conditional
   gradients are supported. The FATES collapse-to-thaw example completes with
   adaptive substeps. Near-liquidus CH inversion now uses liquid fraction to
   retain latent-energy precision on short thaw steps. Event brackets have
   explicit finite resolution; event-time derivatives, full-cover overlap
   boundaries and original host-order parity remain outside this baseline.
   See [evolving_intervals.md](evolving_intervals.md).
5. **Carbon pools and vegetation dynamics — accounting foundation implemented.**
   `biogeochem.respiration` ports storage throttling, carbon-only organ nitrogen,
   whole-plant Q10 maintenance and fixation costs. `state.carbon` and
   `biogeochem.carbon_balance` hold daily cohort buffers, accumulate accepted
   fluxes once, and compute source growth respiration/raw daily NPP. Negative
   NPP and insufficient-storage flags are explicit. `biogeochem.allocation`
   ports phase-one leaf/root repair/storage and phase-two target
   replenishment. `biogeochem.growth` now implements selected source Euler
   stature growth/reproduction, growth masks, final flux normalization and
   bounded convergence/rejection. Generated Fortran fixtures check these
   selected source branches. A synthetic 48-record FATES day integrates cohort carbon over
   96 accepted substeps and checks a noon GPP parameter gradient. Vegetation
   organ pools now support carbon-only maintenance turnover, snapshot leaf
   aging and phase-one repair/storage. Height/maximum-leaf modes 1–5 and
   leaf/root/storage targets have source fixtures and AD checks. Woody modes
   1–5, sapwood modes 1/2, structural targets and source diameter correction
   now feed the three allocation phases after turnover/aging. Structural
   feedback now has a prescribed-environment baseline: source crown/LAI/SAI
   and vertical profiles feed next-day radiation/photosynthesis. Explicit
   shortwave area mixing is available. A bare/vegetated land mosaic now
   connects longwave, heat/water, canopy stores and trial physiology with
   two-day carbon/water/energy journals and a through-trajectory gradient.
   Source root profiles, PFT stress and lagged uptake now replace the shared
   prescribed root path in the example. Multi-cohort radiation mapping and
   other phenological losses and demographic operations remain unbuilt. Keep
   topology fixed initially, then
   document nondifferentiable thresholds and capacity overflow as topology
   evolves. Host soil-carbon/nutrient turnover and vegetation–soil BGC
   exchanges also need selected-configuration ports. Full historical spin-up
   requires those processes. See
   [carbon_accounting.md](carbon_accounting.md) and
   [vegetation_allocation.md](vegetation_allocation.md) and
   [stature_growth.md](stature_growth.md) and
   [vegetation_feedback.md](vegetation_feedback.md) and
   [vegetated_land.md](vegetated_land.md) and
   [pft_roots.md](pft_roots.md).
6. **Replay and evaluate.** Cold-start one member, run nine cycles, save the
   2129-01-01 checkpoint, evaluate the tenth cycle, accumulate monthly means
   using the provided bounds, then expand to the ensemble. Track state changes
   between cycles as diagnostics without changing the prescribed nine cycles.
   Explicitly version provisional fmax/slope choices and member-row alignment.
7. **Gradients and MacBook scaling.** Test finite differences through short coupled
   trajectories, use rematerialized scan/checkpointing for long runs, benchmark
   synchronized forward/backward execution on the MacBook CPU, then optimize.
   Record device, precision, compilation time, steady-state runtime, peak memory
   and trajectory length. Bound ensemble batches by measured local memory.
   Choose and label either gradients conditional on a frozen spun-up state or
   gradients through parameter-dependent spin-up. They are different targets;
   do not silently stop gradients at the checkpoint. Full 126-year backprop is
   a later memory/conditioning problem, not a promise of the leaf prototype.

## Current validation boundary

The canopy isotope source excludes the last active layer. Preserve that for
parity; its unassigned <=1-layer output is explicitly defined as zero here.
Synthetic invariant, masking and finite-difference tests complement generated
Fortran fixtures; they do not establish agreement with historical ELM output.
The supplied monthly means become trajectory targets only after the coupled
stateful components exist. Observation metadata still need documented units,
depths and time aggregation before calibration.

## Progress and remaining work

The current milestone is a differentiable **coupled land/vegetation
prototype with fixed cohorts and prescribed phenology**, with tested source
components and explicitly documented numerical baselines. The numbered
sections differ greatly in size and fidelity requirements; counting them
does not estimate engineering effort or full-model scientific completeness.

| Plan area | Current status | Material work remaining |
| --- | --- | --- |
| 1. Leaf physics | Working baseline, source fixtures and local AD | Broader reference regimes; optional hydraulic/nutrient paths |
| 2. Prescribed canopy | Fixed-topology baseline plus organ-pool geometry/physiology feedback, shared-PFT tapered radiation/profile mapping and source-ordered multi-stratum geometry/host weights | Cold optical branches, competition and general canopy/topology transitions |
| 3. Radiation/atmosphere/energy | Coupled baseline, forcing adapters, intercepted-snow/host-record optical memory, source soil/snow albedo interface and coupler doalb rules | SNICAR cached forcing/historical cutover, source thermal order and aerosol hydrology, full orbital/host scheduler/initialization, historical forcing policies, cold/bare transitions and additional host branches |
| 4. Soil/water/snow/land | Coupled baseline including dry bedrock and equilibrium/perched formulas | Hillslope lateral exchange; event-time accuracy/derivatives, internal snow-layer rules and radiative aging; full cold-start state |
| 5. Carbon/vegetation dynamics | Organ pools, respiration/allometry, turnover/aging and all three carbon-only allocation phases; coupled geometry/root-stress feedback; cold/drought/cohort phenology and source running summaries; persistent living-tissue litter/CWD and soil carbon boundary | General structural transitions, seed banks/recruitment/mortality, cohort/patch operations, parameter mappings and soil BGC state updates |
| 6. Replay/evaluation | Standalone Panama cold start and checkpointed CPU replay with native treefall. The clean restart accepted record 11,953 after correcting roundoff in the held water-stress mean. | Complete nine spinup cycles and evaluation, validate more history fields and confirm member mapping. |
| 7. MacBook/long-run gradients | Two-record directional derivative checked against finite differences. One-day CPU forward and reverse-mode benchmark passed. | Longer-horizon runtime and memory measurements, parameter-dependent spinup gradients and NVIDIA validation. |

Most remaining work lies in vegetation dynamics (5), historical replay (6)
and long-run validation (7), plus the stated physics gaps.
Stage 5 now has carbon accounting, allometric targets, turnover/aging,
diameter consistency and all three selected carbon-only allocation phases.
Structural feedback now includes a short coupled land/vegetation trajectory;
general topology and wider vegetation dynamics are still incomplete;
tiny or uncommitted balances remain explicit.
Vegetation dynamics is a major model port. Historical replay also depends on
versioned initialization and explicit unresolved forcing/parameter mappings.
A completion percentage or runtime/effort estimate needs a defined fidelity
configuration and measured long-run performance; the present prototype does
not establish those. Full nine-cycle spin-up has not been attempted.

The latest full-suite baseline, before the cold-optics increment: all **552 tests passed** in the JAX CPU FP64
regression run (1484.06 s), including shared-PFT aggregation and source-ordered
multi-stratum geometry/host weighting. This is regression/compilation wall
time, not forward model throughput; independent example validation ran during
part of this regression. The preceding root milestone passed 528 tests in
910.69 s; the earlier coupled vegetation/land baseline passed 500 tests in
837.72 s.
The earlier physics-only baseline was 314 tests (996.57 s). The 16-record
FATES collapse/persist/thaw example
also passed with adaptive substeps: 34 accepted advances, 21 rejected trials,
zero final snow/history, water residual below 9e-13 mm and energy residual
below 8e-7 W/m2. See [evolving_intervals.md](evolving_intervals.md) for callback
contracts, precise validation scope and the remaining event-time limits.

The carbon increment passed all 38 focused checks (53.02 s), covering
extracted Fortran fixtures, respiration, daily budgets, accepted-substep carbon
and legacy bulk/padded interval behavior. A 48-record FATES day and noon GPP finite-difference
gradient check passed. See [carbon_accounting.md](carbon_accounting.md) for
exact results; the full suite has not been repeated for this increment.

The vegetation increment additionally passed 72 focused tests (55.35 s)
and the synthetic FATES day/trait-gradient example with a complete phase-one
carbon journal. See [vegetation_allocation.md](vegetation_allocation.md) for
source scope, residuals and final edge-case checks. This was the earlier
phase-one milestone; growth phases have since been added as described below.
These are component/stage checks, not a full vegetation spin-up.

The woody increment adds 37 compiled Fortran cases and 43 JAX checks.
The focused woody/vegetation/carbon/interval run passed **113 tests in 16.38 s**.
It checks source target masses/slopes, diameter-search outcomes, phase-two
allocation, masks, finite-difference derivatives and source-ordered daily
carbon conservation. These component checks do not establish complete daily
vegetation dynamics or historical replay. The previous full-suite physics
baseline remains unchanged; it was not repeated for this increment.

The growth increment adds 18 successful compiled phase-three cases and a
separate source attempt-limit failure, plus 36 JAX checks. The focused run
passed **149 tests in 44.12 s**. It covers all five woody modes, both root/
storage modes, TRS/default schedules, source masks, conditional finite
differences, failed batch members and a daily carbon/diameter gradient.
The updated 48-record example grows both cohorts and passes its full stage
carbon journal and noon GPP gradient check. See
[stature_growth.md](stature_growth.md) for contracts and numerical results.
The full physics baseline was not repeated for this increment.

The geometry/feedback increment adds 22 compiled source geometry cases and
39 JAX geometry/physiology/shortwave-mixing checks. The combined focused run
passed **201 tests in 72.62 s**, including the preceding 149 carbon/vegetation/
interval checks and 13 existing radiation regressions. A two-day trajectory
shows a next-day GPP response to evolving geometry, closes its plant-carbon
journal and matches its Vcmax finite difference through allocation/geometry.
See [vegetation_feedback.md](vegetation_feedback.md) for exact results and
area/temperature boundary assumptions. Coupled land heat/water feedback and
the full historical trajectory remain unvalidated.

The coupled vegetation/land increment adds six mosaic/boundary checks and
passes the **full 500-test suite in 837.72 s**. Its two-day, 192-substep warm
example closes independent carbon/water/heat trajectory journals and its
through-trajectory leaf-carbon Vcmax derivative matches finite differences
within about 0.095%. This validates the selected fixed-cohort, prescribed-
stability path; it does not establish full source-host ordering, cold/general
vegetation behavior or historical replay. See
[vegetated_land.md](vegetated_land.md) for exact boundaries and results.
Earlier focused-run statements above describe their original milestones;
the current full-suite baseline supersedes their test-coverage snapshots.

The PFT-root increment adds 18 compiled source cases and 28 regression tests.
It ports all three anatomical root-profile modes, per-PFT moisture stress,
cohort/PFT mapping and lagged conductance-weighted uptake. The canopy and
soil solver share the processed uptake distribution without weighting it
twice; conductance memory changes only on accepted steps. The full suite
passes **528 tests in 910.69 s**. The updated two-day coupled example closes
its carbon/water/heat journals and its through-trajectory leaf-carbon Vcmax
derivative agrees with finite differences within about 0.0013%. A separate
root-profile parameter check differentiates through a real coupled land
interval. See [pft_roots.md](pft_roots.md) for source scope and results.

The shared-PFT canopy increment ports tapered column accumulation and maps
source radiation/total/exposed profiles back to each cohort NV prefix. It
retains single-leaf-age rate ownership and multiple-age recomputation, and
uses the same PFT IDs for radiation, aerodynamics and root uptake in the
coupled example. Five extracted canopy-assembly reference cases and one
additional unchanged-source optical case were generated. **101 focused
canopy/geometry/root/land tests passed in 263.88 s**, and **15 optical tests
passed in 10.61 s**, including shared-PFT accepted-interval AD/finite
differences and source negative-absorption rejection. Sixteen tests were
added. The full suite was not repeated for this increment. See
[canopy_aggregation.md](canopy_aggregation.md) for the remaining multi-stratum
and cold-optics boundaries.

The stratified-canopy increment adds four compiled sequential geometry
reference outputs and eight tests. Source total-LAI feedback updates lower
crowns/physiology, column mapping keys include stratum/PFT, and host roughness
uses only top crowns while leaf width includes all foliage. The **full
552-test suite passed in 1484.06 s**, superseding the preceding focused-run
coverage snapshots. The two-day, 192-substep example closes independent
carbon/water/heat journals and its final leaf-carbon Vcmax derivative agrees
with finite differences within 0.001%. A separate coupled interval checks
understory GPP sensitivity to upper leaf carbon. Manual three-stratum
comparisons also match unchanged compiled Norman outputs: dense columns are
valid, while the large-gap case retains its source conservation failure.
See [stratified_canopy.md](stratified_canopy.md) for results and remaining scope.

The cold-optics increment adds explicit host-record normalized radiation
memory, source cold optical defaults/first-step scheduling, intercepted-snow
fractions, transactional land/optics commit and a short coupled cold example.
The source-compatible Norman policy preserves finite source results while
retaining a separate strict physical-quality flag. See
[cold_canopy_optics.md](cold_canopy_optics.md) for source ordering, selected
scope and validation. Its focused radiation/interception run passed 33 tests,
the two coupled cold-record/gradient tests passed, and 32 broader canopy/root/
land checks passed. The 552-test full-suite baseline above predates this
increment and was not repeated.

The ground-optics increment ports source soil-color/moisture albedo, explicit
snow-RT blending, soil/snow/pond absorbed-shortwave distribution and NUOPC/LILAC
`doalb` decisions. Optical state is committed with its normalized response;
an evolving-land diagnostic rejects inconsistent optical/flux-area budgets.
The source-phase cold example completes two records and closes water/heat
journals; soil water differentiates through the land solve into next ground
albedo. Validation passed 5 coupled ground tests, 46 optical/land regressions
and 9 reader checks. The supplied site's soil color (17/20 classes) is now
read explicitly. See [ground_optics.md](ground_optics.md). SNICAR optical and
aging reference assets have been fetched from the pinned-default filenames
and checksum-pinned. The JAX delta-Eddington solver, snow-grain aging,
five-band Mie/aerosol mixing, all four snow shapes and optional BC/dust internal
mixing now match compiled source fixtures. Separate direct/diffuse solves,
VIS/NIR weighting, source high-SZA correction and snow/night/unresolved host
branches are implemented as a pure numerical boundary. All 72 SNICAR-focused
checks passed on CPU FP64. Source cached-factor snow-layer redistribution and explicit distributed
snow/underlying-soil heat inputs now exist in the fractional land boundary.
Snow-grain/topology state, prepared-layer geometry and optical snapshots
still need automatic accepted-record driver integration; the coupled cold example
continues to prescribe snow spectra. See [snicar.md](snicar.md) for exact
boundaries, quality policies and evidence. The absorption/heat increment
passed 86 combined SNICAR/component checks, two coupled land checks and 29
routing/land/phase regressions; this is not a new full-suite result.

The source topology increment adds `SnowTopologyState` and pure
`divide_snow_layers`/`combine_thin_snow_layers` kernels carrying grain radius
and eight extensive aerosol stores with water/heat. Nineteen compiled-source
cases and four padding/gradient/composition checks pass. A composed source
merge/divide → grain aging → SNICAR path conserves aerosol mass and
passes an aerosol-to-albedo AD/finite-difference check. These functions do not
yet replace the driver equal-depth remapper: low-ice elimination, pack-collapse
transfers, event ordering and atomic optical memory remain necessary. See
[snicar.md](snicar.md) for the stage contracts.

Source low-ice removal and shallow/dilute pack collapse now return explicit
soil/unresolved/discarded-water, original enthalpy and aerosol-loss receipts.
The ordered topology driver applies removal/collapse → merge → divide and
checks the aggregate journal, preserving the source internal-energy change
from unchanged receiving temperature. Thirteen compiled cases cover these
removal/collapse branches and complete-melt zero-mass layers. Host thermal-
phase receipt application and atomic grain/optical-memory integration remain
open; the legacy thermal remapper has not been replaced by an incomplete path.

The thermal receipt adapter now applies ordered source topology proposals to
ordinary-soil `WaterCycleState`, jointly equilibrates soil/collapsed ice and
routes melt/pore excess to the pond. It preserves the separate source numerical
energy change and rejects mismatched original-store budgets. A near-liquidus
precision defect in the joint phase/pore solve was fixed using an unfrozen-
water-fraction root, retaining the existing heat tolerances. Historical
thermal-step installation, grain/aerosol memory and optical-clock atomic
commit remain open; this adapter is not a historical replay claim.

A post-transfer optical proposal now connects source topology and thermal
receipts to grain aging, inactive aerosol cleanup/concentrations, SNICAR and
next ground albedo. `state/snow_optics.py` defines fixed-shape grain/aerosol
memory. Explicit refreezing and after-interception snowfall remain required
inputs. Resolved/unresolved/no-snow and aerosol-to-ground-albedo gradient
checks pass. Verification passed 137 combined numerical/proposal checks and
28 broader routing/collapse/phase regressions, plus direct phase checks;
these are overlapping focused selections, not a new full-suite result. Installing this proposal and its optical cache transaction in
the actual land record, with source thermal/topology timing, remains open.

The snow optical transaction now commits post-topology land, every-record
grain/aerosol memory and scheduled canopy/ground/SNICAR snapshots atomically.
The clock carries SNICAR initialization explicitly, preserves source cold
history/sentinel factors through the FATES-only special first record and
validates all optics before selecting any state. Incomplete records also
roll back. Clock/proposal checks and all five existing coupled ground-optics
land regressions pass, including cold records and an albedo gradient.
The historical thermal kernel still needs to call this pipeline
with source topology/phase timing and refreezing diagnostics; its legacy
remapper has not silently been replaced. See [snicar.md](snicar.md).

A fixed-identity snow thermal mode and `source_fractional_land_step` now
install source topology after the actual coupled land heat root, with thermal
receipt application, overflow routing, grain/aerosol remapping and explicit
numerical-energy accounting. Heat-stage refreezing diagnostics are exported
and converted to column area once; a post-step helper feeds actual rates into
grain aging and atomic optics. Coupled root/gradient, full optical transaction,
collapse and snow-free records pass, with 7 snow-kernel and 11 land/water/solar
regressions. The historical evolving/adaptive driver still needs this path,
consistent cached layer forcing and accepted-rate integration. Source lagged
thermal order, aerosol deposition/scavenging and full replay remain open.

The source path is now selectable inside evolving cover and adaptive stepping.
`EvolvingSnowMemory` carries radii/aerosols and source T/liquid-fraction/activity
diagnostics without duplicating conserved snow pools. Accepted-only snowfall
and fixed-index refreezing integrals feed once-per-record grain aging and an
atomic commit that stores aged memory inside the evolving state. Nine new
checks cover retries, conditional AD, batching, empty cold state, rate lookup,
commit and real controller exhaustion; 25 existing controller/clock/evolving
checks pass. Historical vegetation/forcing cutover, cached layer forcing and
a shared-grid batch-clock policy remain open, alongside source thermal-order
and aerosol-hydrology work.

## Next concrete work package

**2026-11-20 tropical integration status.** The [forcing preflight](../tools/preflight_cheng_forcing.py)
uses the existing forcing reader and was verified against all 168 archive files
and 122,640 centered hourly records. It also rejected an incomplete archive.
The [versioned replay configuration](../src/gpu_ctsm/driver/cheng_config.py)
validates forcing and site coordinates, selects the archived member row,
and requires explicit atmospheric policy and cold-start provenance. The
historical policy choices, member mapping and full cold-start checkpoint
assembly remain open. The
[soil initializer](../src/gpu_ctsm/driver/cheng_cold_soil.py) now reproduces
the pinned 272 K natural-soil default and the liquid/ice mass split. All
16 focused CPU FP64 tests passed in the workspace. The
[FATES cold-cohort initializer](../src/gpu_ctsm/driver/cheng_cold_cohorts.py)
implements native competitive C12 cohort creation from explicit initial
PFT traits and site phenology, including initial organ pools and insertion
order. The [primary-patch initializer](../src/gpu_ctsm/driver/cheng_cold_patch.py)
adds source age, C12 seed/litter stocks, running histories and initial patch
topology for the competitive no-LUH branch. The [member parameter binder](../src/gpu_ctsm/driver/cheng_parameters.py)
applies the archived row to explicitly selected soil and PFT groups and
requires a provisional fmax/slope column choice. Cold patch preparation
now connects the existing spread and canopy organizer before first optics,
verified with cold stocks and native crown allometry. The
[single-patch checkpoint assembler](../src/gpu_ctsm/driver/cheng_cold_checkpoint.py)
uses that geometry for the source cold optical clock and initializes the
carbon phase, environmental memories and held exports around explicit land
and soil/methane input states. The CPU test joins cold soil and cohorts to
real radiation preparation. The [snow-free land initializer](../src/gpu_ctsm/driver/cheng_cold_land.py)
supplies zero pond, canopy water and snow stores. The
[soil biogeochemistry initializer](../src/gpu_ctsm/driver/cheng_cold_biogeochemistry.py)
uses the native depth cutoff, C:N ratios and zero mineral N, and initializes
the existing methane checkpoint. Both are now used in the coupled cold
checkpoint test. Binding Panama-specific physical and cascade parameters,
a multi-patch optical clock and historical execution remain open.
The [replay record builder](../src/gpu_ctsm/driver/cheng_records.py) maps
bounded record ranges to real forcing and next-record look-ahead while
preserving the monotone model clock. Tests verify the 2128–2129 transition
on the full Panama archive. The replay records carry the selected source
albedo rule. Offline LILAC derives the calendar inputs from model time;
NUOPC requires the explicit atmospheric schedule. The Panama surface
reader retains elevation, slope in degrees, elevation standard deviation and
FMAX in the replay manifest, before any member-specific override. The first
two Panama archive records commit through the coupled driver and satisfy
water, energy, C and N tolerances (CPU FP64, 113.19 s including compilation).
This diagnostic uses a synthetic demographic/physical checkpoint and
explicit provisional atmospheric settings; the native Panama cold-start
trajectory still needs site parameter binding. The
[Panama soil-column adapter](../src/gpu_ctsm/driver/cheng_soil_grid.py) matches
all 15 thermal layer centers against the archived history and maps the ten
surface texture layers using the native node rule. The five hydraulic group
boundaries remain an explicit configuration input. The same adapter derives
native thermal mixture fields from mapped texture, explicit constant values
and the selected porosity. Member override ordering remains explicit. The
[CTSM cold-parameter reader](../src/gpu_ctsm/driver/cheng_ctsm_traits.py)
provides native thermal constants and six-pool CENTURY stock, C:N and depth.
The file selected by the local CLM6.0 namelist is
[ctsm60_params.c260518.nc](https://ns16001b.web.sigma2.no/datalake/inputdata/lnd/clm2/paramdata/ctsm60_params.c260518.nc).
The local input copy is in `data/reference/ctsm_defaults` with SHA-256
`139294edfc590456831f28dea1e51b3c1c6d716f66b42ed1883750dcd0a8d62e`. The
[pinned FATES trait reader](../src/gpu_ctsm/driver/cheng_fates_traits.py)
provides initial density, height, seed stock, and allometric traits for
explicitly selected source PFTs and retains the parameter file hash. It
accepts the member-specific SLA and wood-density overrides. The archived successional
types still need an explicit mapping to source PFT defaults. The
[cold-column assembler](../src/gpu_ctsm/driver/cheng_cold_column.py) combines
the real Panama texture, selected member hydraulics, CTSM thermal constants
and CENTURY cold stocks. It applies the native non-aquifer 5000 mm baseline
and places the initial water table at the configured bedrock interface.
The integration test uses provisional paired hydraulic groups.
The [Panama cold-start assembler](../src/gpu_ctsm/driver/cheng_cold_start.py)
joins the column and FATES states and cold optics using the first archived
forcing record. A CPU FP64 integration test creates and exactly restores
this checkpoint with the prepared forcing provenance and both parameter
file hashes. It uses provisional soil groups and two copies of the pinned
evergreen tropical source PFT before archived trait overrides. Runtime
physical and optical producers now accept the selected column, PFT root
traits and current-patch canopy parameters. The first physical diagnostic
exposed an interval journal shape mismatch: uptake has ten hydrologic
layers while the thermal state has fifteen. The journal and cold gas/root
memories now follow the hydrologic axis. A physical acceptance rerun and
Panama-specific daily and soil/gas boundary inputs remain open. The
first cold interval reached its solver but rejected all substeps. A
substep trace and an isolated native cold-column check located the initial
failure in Richards validation, which rejected the exact zero liquid at
272 K. The solver now admits nonnegative liquid with the same conservation
checks. Eight soil-physics tests pass, including an ice-only column with
zero external flux and exact zero liquid after the step. The Panama physical
record then passed after making the perched and lateral slope settings
consistent. The pinned CTSM reader now supplies both drainage branches. The repository
test restores the Panama cold checkpoint and commits two archive records
through physics and optics with pinned drainage and updated soil albedo
(87.74 s, CPU FP64).
The methane site binding uses the archive surface AREA and verified ESMF
weights at the forcing coordinate. The pinned reader also binds the six
CENTURY lifetimes and respiratory fractions, decomposition scalars, and
split-N reaction and competition parameters to the Panama texture. Seven
focused configuration/reaction tests pass. The Panama reaction boundary
now derives field capacity and mineral bulk density on the actual grid and
runs a valid first CENTURY/split-N reaction proposal from native cold stocks
and cold methane oxygen memory. Transport and nitrate leaching inputs come
from the same pinned file. The reader also binds methane production,
oxidation, diffusion, aerenchyma, and redox parameters and converts archived
forcing pressure and temperature to atmospheric molar concentrations using
the pinned atmospheric methane mixing ratio. Coupled advancement with the
daily and soil/gas producers remains open. The
[Panama soil–methane input binder](../src/gpu_ctsm/driver/cheng_soil_methane.py)
uses the selected member and native gas defaults on the ten hydrologic
layers and retains all 15 thermal layers for water storage. The physical
adapter replaces cold snapshots before calling leaching and methane.
Running leaching directly on the ice-only pre-physics state rejects the
source dry-column denominator; the coupled test uses accepted post-drainage
liquid instead. Two Panama records pass the combined physical, optical,
CENTURY and methane transaction from the restored cold checkpoint
(38.36 s, CPU FP64 with a warm compilation cache and provisional gas
surface conductance). Daily demography is still separate from this test.
The source runner now preserves the chemical-first litter layout expected
by CENTURY at arbitrary decomposition depth. The cold inventory stores the
leaf/root reciprocal expected by the daily driver. The FATES trait reader
applies the archived shared leaf and root lifetime and background mortality
to the selected PFTs and reads their native reproductive allocation traits.
The Panama first daily patch proposal now passes on the accepted physical
interval. It uses the ten-layer root, litter and phenology grid, synchronized
running histories and the source disabled state for unset senescence.
The first Panama cold-start record now commits through the full atomic
driver with the daily gate, patch restructuring at zero treefall demand,
litter export, updated optics, and soil–methane. Patch memory uses native
history copy and fusion rules. This checkpoint regression uses provisional
soil–methane boundary settings and single-patch optics.
The stateful Panama diagnostic can extend this checkpoint through January
with `CTSM_PANAMA_DIAGNOSTIC_RECORDS=1488` on the same cold-cohort test.
It reports progress per model day with pytest output capture disabled.
Its January ledger tracks accepted water, energy and GPP integrals.
Set `CTSM_PANAMA_DIAGNOSTIC_CHECKPOINT` to a file path to save each accepted
chunk and resume from its recorded position, with its monthly ledger intact.
The first 49 archived records passed from the restored Panama cold inventory,
including both daily gates, record budgets and exact ledger coverage.
A January-only run accepted 1,440 records before it ran out of look-ahead.
With February look-ahead and forward-only adaptive stepping, all 1,488
January records passed on CPU FP64 in 1,115.50 s including test setup and JIT.
The saved diagnostic checkpoint passed leaf checksum verification and contains
31 daily vegetation updates, exact January coverage of 2,678,400 s, and the
accepted GPP and water/energy integrals. This is a cold-start diagnostic
with provisional inputs, before the prescribed spinup and evaluation.
Restarting from the saved January state accepted the next 49 February
records and preserved January's ledger exactly while accumulating February.
The cold assembler now supports spare patch slots with primary-land identity,
batched optics and cohort carbon, and zeroed patch water and gas exports.
The archived native-treefall diagnostic uses three slots and a provisional
10,000 m² site. Its first two records pass all four budgets on CPU FP64.
The first daily gate consumes a fresh patch identifier, then native
structure cleanup leaves one active patch with the full site area.
Restart from record 48 passed record 49 and its second daily gate after
the non-disturbance mortality calculation was changed to the native
complementary-fraction form. At full treefall fraction this gives exact
zero natural-death and seed-rain loss from canopy cohorts.
The standalone [Panama replay](../examples/panama_replay.py) accepted and
saved the first two records using the complete forcing archive and native
treefall. The standalone restart passed through record 97 and the third
daily gate. The checkpoint seeded the full-archive run under
`data/generated/panama-replay/` with the same provisional input manifest.
The spinup advanced through January with native treefall and all four record
budgets enforced, then rejected record 2,534 in February. The 30-second
Richards trial could not meet evaporation demand from the dry surface layer.
The non-aquifer path now transfers that deficit from deeper liquid and
accounts for the transfer in adjacent interface fluxes. A focused test
checks per-layer closure and rejection when deeper liquid cannot supply
the deficit. The scoped CPU FP64 archive restart passed records 2,534–2,545
and seeded `spinup-dry-layer.npz`. That run rejected record 2,551.
A bounded restart accepted and saved record 2,550. Record 2,551 failed the
surface-temperature root while water and energy closed. The fractional
land solve now chooses the CTSM soil-humidity branch from the stored soil
temperature and holds that choice during each substep's nonlinear solve.
Ten focused CPU tests passed and the archive restart accepted records
2,551–2,562. The production restart uses `spinup-humidity.npz`. It
completed March and published a checkpoint in April at record 4,338.
Record 4,789 later exposed a soil surface-temperature root just above
the 330 K Newton ceiling. Expanding the search range to 350 K let records
4,789–4,800 pass the original convergence and budget gates on CPU FP64.
All six fractional-land tests passed with the expanded search range.
Production replay resumed from `spinup-warm.npz` at record 4,800 and
completed April at record 5,760, May at record 7,248 and June at record 8,688.
Full spinup and evaluation are pending.
The two-record coupled trait directional derivative still matches finite
differences after the hydrology and humidity changes (CPU FP64, 569.98 s
including compilation). This covers a short trajectory. Long-run gradient
memory and parameter-dependent spinup derivatives remain open.
The [coupled benchmark](../examples/benchmark_coupled.py) measures synchronized
forward and reverse-mode execution on the selected JAX device. On CPU FP64,
the one-day fixed-topology tropical case accepted 96 substeps and produced a
finite trait gradient. Three repeats gave medians of 4.60 s forward and
12.89 s for value and gradient under shared host load. The 30-day CPU FP64
case accepted 2,880 substeps and produced a finite, nonzero gradient. One
synchronized sample took 91.86 s forward and 534.16 s for value and gradient.
XLA reported 412,264 temporary bytes for the gradient executable. CPU device
allocator statistics were unavailable. These are fixed-topology runs under
shared host load. Spinup derivatives and NVIDIA measurements remain pending.
The evaluation ledger now supports archived `GPP`, `EFLX_LH_TOT`, `FSH`
and `QRUNOFF`. Heat and runoff are integrated over accepted substeps,
with deferred liquid drainage added at record completion. Twenty focused
tests passed, including mutable evaluation ledger round-trips and loading
spinup checkpoints with the earlier field inventory. The actual archive
reader verified 168 monthly values and matching units for each field.
A coupled spinup smoke restored checkpoint 11,952 and accepted records
11,953–11,954 with the expanded flux code and all production gates enabled.
The full evaluation and parameter-row to history-member mapping remain open.
A separate 49-record archived-forcing diagnostic with the synthetic state
committed through the second daily gate with all four budget checks. The
first synchronized CPU FP64 record took 99.57 s including JIT, and the next
48 took 30.91 s combined. These are single-patch diagnostic timings.

The single-patch configured demographic driver passed all eight tests in
`test_tropical_source_record.py` in an isolated worktree. The tests cover real
recruitment, next-record feedback, exact checkpoint round-trip and a second
daily gate. The reviewed two-file change is integrated into the local workspace. The
isolated baseline is pinned at `eb922dffe`.
[Run evidence](agent_run_log.md)

Run real multi-patch treefall through the integrated driver baseline. The [treefall brief](agent_tasks/treefall_driver.md) defines
acceptance. The shared radiation clock now accepts batched Norman patch
responses and rolls back the full site update if a patch is invalid. The
example's optical finalizer now reads every post-dynamics patch with a
batched clock. A two-patch regression isolates the changed patch's radiative
weights. The shared-column boundary kernels now reduce ground heat and
vapor by patch area and root-water extraction by patch area and
transpiration, preserving separate ground tiles and unmet root demand.
The water cycle now accepts patch-resolved interception and wet evaporation,
routes weighted throughfall once, and reconciles the column store with the
patch stores. The fractional land solver evaluates a batch of patch canopies
at each shared ground-temperature trial, reduces their fluxes, and advances
one soil column. A two-canopy test checks distinct canopy temperatures and
closed column water and energy budgets. The snow-free adaptive host now
carries patch canopy stores across accepted substeps and journals aggregate
transpiration and layer extraction. The example now connects real FATES
physiology to this path and preserves patch-by-cohort carbon rates and the
accepted drainage endpoint. Treefall records donor areas for conservative
remapping of patch canopy water and diagnostics through spawning, fusion
and termination. The coupled positive-treefall regression now commits a
second patch, advances the following record, checks all four budgets,
reproduces the uninterrupted checkpoint after exact restart, and rolls back
on rejected gas forcing. The accepted plant-water integrals follow patch
area through treefall and are reconciled against the column totals before
being passed to methane. All 12 tropical source-record tests passed on CPU
FP64. JAX reported a future scatter integer-cast warning.
Historical acceptance then proceeds through an instrumented
single-member month, nine spinup cycles, the tenth evaluation cycle with monthly
comparison, and ensemble validation. The reference reader verifies the
archived 168 evaluation intervals and compares complete monthly ledgers
with matching units and dimensions. History member selection is explicit
pending confirmation of parameter-table row alignment. The [agent workflow](agent_workflow.md)
defines how to delegate and review each package.


**2026-11-19 carried mortality/disturbance increment:** Typed source cohort
mortality now preserves independent native dmort, component diagnostics,
logging fields, uninitialized recruit sentinels and the recipient-retained
dgmort fusion quirk. Original selected Copy/fusion statements provide native
references. A pre-growth patch snapshot matches counts/age/DBH/storage before
calling actual crown geometry, refreshes cached c_area, carries calculated
mortality and jointly caps explicit disturbance/LUH rates in one atomic patch
proposal. Positive logging demand rejects this selected logging-disabled
producer. The carried state passes actual recruit insertion/new fusion,
mature fusion and treefall after current counts/carbon change, without
recomputing the pre-growth rates. The 85-test adjacent selection passes in
44.91 s (maximum RSS 1.22 GB, zero swaps); an additional exact typed restart
check passes in 3.64 s. See [mortality.md](mortality.md). Full source daily
checkpoint publication with changing counts and patch topology, remaining
host fields, other disturbance modes, initialization and replay remain open.

**2026-11-19 treefall spawning foundations:** The pre-integration woody
top-canopy area rate, joint disturbance/LUH daily cap, post-integration
surviving/copied/dead counts and complete non-burning litter donation now have
compiled-original references. Annual area-rate and daily mortality caps retain
their different native placement; a pathological high-rate count imbalance is
exposed and rejected. Existing litter donation transfers fragmentation and
seed-decay receipts, while other pre-disturbance input diagnostics stay put.
Death-litter routing now has a complete-original 13-case procedure reference,
including direct storage-to-seed release and absolute site diagnostics. Atomic
donor transfer, native positive-survivor insertion, donor/new-patch cohort
cleanup and grouped treefall spawning are implemented. The grouped path uses
actual component producers, youngest-first area sums, oldest-first donors,
native category pseudo-age insertion, area correction and whole-site rollback.
The 72-test selection passes in 133.06 s, including whole-boundary reverse AD;
maximum RSS 3.36 GB and zero swaps. Fire/logging/LUH spawning, full host
assembly and replay remain open. See
[patch_dynamics.md](patch_dynamics.md) for verification evidence.

**2026-11-19 patch history increment:** Complete original EMA initialization,
update, fusion and copy procedures provide native references for unknown
sentinels, startup weights, capped clocks and different initialized indices.
Typed patch histories now include temperature fixed-day/acclimation/long-term
summaries, per-PFT water stress and optional TRS history fields. Source Create
defaults, CopyPatchMeansTimers semantics, distinct fixed/EMA fusion and atomic
history rollback are implemented. The 56-test summary/history selection passes
in 8.93 s, including real patch-pair integration and reverse AD. This fills the
EMA-history primitive gap; it does not complete all cohort/patch host fields,
environmental checkpoint assembly, initialization or replay.
An additional actual grouped-spawning check passes in 20.57 s, copying the
last donor's complete fixed/EMA/TRS histories through real cohort cleanup.

**2026-11-18 small-patch termination increment:** Native competitive neighbor
preference, youngest protection, retry-based label adoption, nocomp first-match
fusion, warning counts and rare-class removal are now implemented. Original
termination, area-check, numbering and land-use-vector routines are compiled
in a 23-case reference with explicit pair/stock/driver boundaries. Area
roundoff preserves absolute plant counts and exports the signed litter/seed
resize increment with source arithmetic. Whole-site rollback includes allowed
flags and previous numbers; focused checks include real late history failure,
inactive NaNs and reverse AD. The initial 26-test selection passed in 79.95 s. The combined selection
passes 124 tests in 224.98 s, followed by two added native branches in 21.14 s,
with no failures/errors/skips. Maximum resident set was 3.39 GB, zero swaps;
these are component regression metrics. Details are recorded in
[patch_dynamics.md](patch_dynamics.md).
Spawning and full host/EMA memory assembly are next, followed by demographic
environmental integration, initialization and tropical replay.

**2026-11-18 patch-fusion input increment:** Complete C12 litter/seed stock
and pending-flux fusion now has a compiled-original `FuseLitter` fixture,
per-component receipts, stock-carbon accounting, derivatives and rollback.
Fixed-window patch history preserves native index-zero no-op behavior with
compiled `FuseRSumm` references. Structural profile accumulation and the
age/minimum-biomass/profile-difference predicate have native fixtures, exact
bin/threshold tests and conditional gradients. The focused selection passes
38 tests (4.49 s, zero failures/errors/skips); see [patch_dynamics.md](patch_dynamics.md). Two-patch
inventory transfer is now implemented: native donor insertion/ancestry, scalar
patch means, complete cohort/canopy memory, literal history clocks and
whole-pair rollback pass a 78-test adjacent selection (36.81 s). Absolute
cohort number, area and plant/litter/seed carbon have independent journals.
Native pair references cover five list layouts; complete litter/history
producers are independently compiled. The enclosing youngest-first fusion
now preserves native pointer advances, per-merge tolerance resets, PFT/group
profile refresh and the pre-cohort profile cache. A complete-original loop
fixture covers 13 cases with explicit held producers, while separate checks
exercise actual crown/cohort fusion and reverse AD with inactive NaNs. The
combined selection passes 96 tests in 143.92 s, followed by a real late-clock
rollback check after an earlier valid merge. Full patch-history/EMA assembly,
spawning remain next; small-patch termination is covered by the increment
above. These components do not certify full
patch dynamics or environmental replay.

**2026-11-18 canopy transfer increment:** Native height-weighted and
rank-ordered promotion/demotion, capacity-checked whole/split transfers,
complete represented-memory copies and source insertion ancestry are now
implemented. Compiled-original `PromoteOrDemote` fixtures cover 15 cases with
explicit geometry/value-copy boundaries. Movement journals retain source
reproduction exclusion and rounded zero-count originals for level-1 removal.
Site spread has a compiled-original loop fixture across two patches, old-area
receipts, equality and bounds. The combined canopy/cohort selection passes
140 tests in 54.92 s (zero failures/errors/skips). The enclosing single-patch
demotion/fusion/promotion
balance loop is now implemented with native termination, area-query cache
refresh, yesterday-layer fusion, retry bounds and full inventory/litter/
canopy-memory rollback. Its original compiled-control-flow reference holds
allometry/copy/litter/fusion producers at explicit boundaries; real nonlinear
allometry/fusion and reverse-AD integration checks are separate. Its focused
selection passes 20 tests in 66.19 s, including native tenth-attempt failure,
real allometry/fusion, reverse AD and memory rollback. The combined selection
passes 160 tests in 118.55 s with no failures/errors/skips, maximum resident
set 2.71 GB and zero swaps. These are test-process measurements, not replay
or long-run performance acceptance. See
[canopy_structure.md](canopy_structure.md). Patch spawning/fusion/termination,
full demographic environmental feedback, cold
initialization, historical replay and long-run acceptance remain open.

**2026-11-18 cohort lifecycle increment:** Fixed-capacity C12 inventories,
atomic recruit/seed insertion, source creation fields and native insertion-
then-sort ordering are implemented. Original compiled procedures cover ties
and crossed old heights. All three termination levels and direct signed
`SendCohortToLitter` fate have native fixtures, independent journals and whole-
inventory rollback. Zero-count/depleted old cohorts survive insertion until
their native termination consumers. The lifecycle/adjacent selection passes
81 tests (27.00 seconds). See [cohort_lifecycle.md](cohort_lifecycle.md).
Crown inverse and default crown-area/number-conserving fusion geometry now
have component implementations and 141 adjacent tests pass (29.55 s; see
the lifecycle document). Crown inverse includes compiled native references
and implicit-root forward/reverse AD. Inventory fusion now implements native
full-list traversal, eligibility/relaxation, C12 pool/memory weighting and
sentinel handling with explicit additional-host-memory validation. The
compiled-control-flow fixture covers 13 cases, holding geometry at an explicit
analytic boundary; separate tests exercise actual crown inversion/fallback.
An atomic recruit -> level 1 -> fusion -> level 2 boundary now rolls back
cohorts, seeds and litter together on late failure. The broader selection
passes 202 tests (62.02 s); the final host-memory/atomic-boundary selection
passes 25 tests (24.86 s), all without failures/errors/skips.
Next implement patch disturbance and connect the canopy organization to
environmental checkpoint/physical
feedback with changing counts. Full cold initialization, archive-driven
spin-up/evaluation and long-run AD/performance remain active requirements.

**2026-11-18 population/recruit construction:** Actual daily allocation now
feeds a combined pre-disturbance population/age/seed proposal with one
independent plant/litter/seed/soil/export journal and late rollback. Explicit
pre-growth mortality snapshots and pending patch disturbance are retained.
Default C12 recruit phenology, seed-limited counts/debits, native recruit
trimming, youngest-leaf initialization and all five height inverses are
implemented. Native fixtures cover inverse diagnostics and recruit budget/
phenology; 143 adjacent tests pass in 51.58 seconds. See
[recruitment.md](recruitment.md). Candidate cohorts now have capacity-checked insertion and source
termination/fusion; enclosing canopy organization and patch disturbance remain
before complete environmental publication with changing counts. Full cold
initialization and archive replay remain required; these components do not
establish a completed demographic trajectory.

**2026-11-18 source seed increment:** C12 reproductive release, dying-storage
seed rain, cross-patch/localized/dispersed rain, default viable/germinated
stocks, phenology gates and direct decay export to soil now have original-body
compiled fixtures and independent journals. The seed/mortality/death regression
passes 32 tests (4.32 seconds); record compatibility passes 44 tests (176.97
seconds). See [seeds.md](seeds.md). These proposals still need complete daily
checkpoint integration. The source audit establishes mortality before current
growth/turnover/age updates, followed after growth by seed release, litter/seed
integration and only then count reduction. Preserve that snapshot/order while
binding actual PFT stress, population counts, persistent seed banks, direct
soil decay and allocation/NPP receipts. Recruitment and patch/cohort dynamics,
full cold initialization and historical replay remain active requirements.

**Current tropical increment (2026-11-17):** A real snow-free source-phase
binding now passes 49 records across the cold partial and next steady daily
gate, including physical/daily vegetation/soil C/N/methane/optical selection
and late-gas rollback. The binding corrected an explicit FATES chemical/depth
litter transpose and removed the snow-only carbon-receipt requirement.
Rematerialized record scans, complete typed/checksummed NPZ restarts and
explicit-bound monthly accumulation are implemented with focused tests. See
[tropical_validation.md](tropical_validation.md) for configuration, measured
test results and limits. Validate the new coupled restart/trait gradient,
broaden regressions, then extend actual plant/patch gas transport, demographic
operations, full cold state and archive-driven replay. Snow-specific work in
the older work-package notes below is deferred for the active tropical target.

The updated tropical binding now publishes held native anatomical patch roots,
fine-root carbon and woody crown fraction, and supplies actual accepted
transpiration/root-extraction integrals to methane. Three updated forward/
restart/49-record checks pass (96.27 seconds); a shared-scan two-record
forward-mode trait derivative matches finite differences (372.19 seconds).
The expanded adjacent regression passes 97 tests (92.15 seconds). The first
unrolled reverse-mode attempt was stopped for memory pressure; these results
do not establish reverse-mode spin-up or historical performance. Native
non-hydraulic mortality rates/root-temperature gates/count derivatives and
conservative natural-death litter/seed proposals are now implemented, with
18 focused tests (3.04 seconds). See [mortality.md](mortality.md). Next bind
source reproduction/seed and population/patch operations with independent
carbon receipts, then full cold initialization and archive replay. Ground
tracer conductance and explicit N/mineral policies still need host mapping.

The source's distinct optical `sabg` and current-area thermal `sabg_chk`
budgets now have a standalone kernel and explicit evolving-driver policy.
A six-case compiled audit
verified that the source solar and SEB checks use different absorbed SW when
optical and flux snow fractions differ (e.g. 159 versus 118 W/m2). Retain a
strict default check; source compatibility independently verifies cached
reconstruction and journals the area exchange. `CachedRadiationInputs` now
wires canopy/bare transmission and current-layer redistribution into the
evolving step after cover/activation, including the first slot of a newly
resolved snowfall. It supplies canopy energy absorption from the same clock.
Finite snow-albedo history is retained at cached zero cover. The synthetic
vegetation record now accepts `SnowRecordParameters`, combines accepted
carbon/snow/SW rates, prepares record grain/RT and atomically commits land,
lagged vegetation memory, grain memory and clock. Both SW journals remain
explicit. Finish historical forcing/phase policies and full cold-start initialization; this
record composition does not supply missing vegetation dynamics or full replay.
Six source-record checks pass for initially empty/resolved snow, refreshed
and held optics, accepted carbon/snow/SW journals and transactional rollback;
one existing vegetation-only interval also passes. `clocked_carbon_day` and
the example's `advance_clocked_day` now integrate daily buffers and staged
allocation around these records, with a record commit gate, duplicate/time
guards and independent whole-day carbon/water/heat/SW journals. Six buffer
guards and three full-day/two-day success, rollback and feedback checks pass
on CPU FP64. The two-day check retains both days' litter/pending receipts,
feeds allocated plants back into geometry and closes outer carbon/water/heat
journals. A full clocked-day leaf-carbon/Vcmax AD versus finite-difference
check passes on CPU FP64 (grazing disabled). Next verify original
host midnight geometry/optical ordering and extend historical
forcing/initialization and vegetation loss
and demographic branches; do not treat fixed-topology days as full FATES.
See the source-audit section in [snicar.md](snicar.md).

Integrate cached SNICAR layer forcing into the historical vegetation/forcing
record and complete fully buried/bare structural/store transitions, with exact host scheduling
and resolved/unresolved radiation-stage ordering. Source ordinary-soil
moisture albedo, snow spectral blending and source soil/snow absorption now
exist; ordinary-soil pond area uses soil optics in this source branch.
The current snow spectra remain explicit RT inputs. Selected intercepted-
snow optics and explicit radiation memory now exist. Source canopy
geometry now updates multiple prescribed strata in order, carrying total LAI
above into lower crowns and physiology, with top-only roughness/displacement
and all-strata leaf-width weighting. Shared-PFT tapered radiation/profile
aggregation maps physical strata/PFT columns back to cohorts. Stratum IDs
remain fixed; competition, promotion/demotion and store transfer remain open.
See [stratified_canopy.md](stratified_canopy.md) for contracts and verification.
Source root-profile modes, per-PFT stress, cohort/PFT mapping
and lagged conductance-weighted extraction now exist, with explicit memory
committed only on accepted substeps. Current geometry/radiation caches feed
trial temperature/humidity/resistance/stress physiology in the land heat
root. Canopy/soil consume the same processed uptake distribution once.
The two-day example now uses distinct PFT anatomical profiles and thresholds
and differentiates through the conductance-memory feedback.
See [canopy_aggregation.md](canopy_aggregation.md) for source rate ownership,
array contracts and current verification. Single-leaf-age cohorts follow
the source tallest-to-shortest physiology traversal order; multiple leaf
ages recompute cohort rates.

Add cold/snow/pond vegetation-transition cases and the configured
atmospheric-stability feedback. A compiled buried-bin fixture reproduces
negative source leaf absorption; opt-in source compatibility preserves it
with physical-quality flags, but the scientific/host treatment remains open.
Explicitly handle zero or
overfull cover, source spread/competition and structural store transfer.
The selected clock uses `BulkDiag_FracWet`, `FatesRadiationDriveMod` and
`clm_driver.F90` next-step scheduling, with local-versus-column conversion and
transactional memory. The source NUOPC/LILAC decision rules are ported, but
the caller still supplies the atmosphere's next solar day and land calendar/
look-ahead zenith, and the snow RT solution. Source first-step land/plant state,
adaptive-versus-unsplit host ordering, and full scheduler/ground-optics
integration remain required. The original warm example still recomputes
radiation from each supplied record.
Carbon-only grazing now follows budget -> grazing -> turnover, with compiled
source gate/loss cases and separate consumed/litter/atmosphere receipts in
the daily allocation stage. The coupled grazing day also passes: explicit
source crown geometry and all allocation phases retain both loss receipts,
close the daily carbon journal and change next-day plant state. Parameter
mapping and chemical litter/soil routing remain open; see [herbivory.md](herbivory.md).
Prescribed carbon12 phenological drop/flush now precedes the budget and
preserves sequential storage transfers and additive litter/net-allocation
receipts. Daily allocation uses combined phenological/maintenance turnover;
the full journal consumes `stage.total_litter`. Twenty-one compiled source
cases and integration/AD regressions pass (110 tests including existing
vegetation/growth/grazing checks). A coupled 48-record prescribed-phenology
day also passes, including deciduous maintenance flags, all allocation
phases and independent carbon/water/heat journals. Per-event call gates
support mixed woody/non-woody batches without zeroing uncalled cohorts.
The source cohort leaf-on/off decisions, elongation, deficits and call order
now generate operations from explicit site/PFT drivers. Optional persistent
cohort phenology metadata survives growth, and daily callbacks use updated
targets/status. Twenty-three compiled source cases and broader conditional
AD/allocation regressions pass (137 tests). A coupled 48-record controller
check also passes, with per-cohort status/target feedback and independent
carbon/water/heat closure.
See [cohort_phenology.md](cohort_phenology.md). Then extend environmental
phenology transition rules. Source cumulative/date memory and site cold
defaults are now ported with 12 compiled cold/memory cases and 15 CPU FP64
checks. The root-weighted moisture, temperature window, exact frozen/dry
gate, second-layer fallback and relative calendar defaults are explicit;
see [site_phenology.md](site_phenology.md). Cold GDD/chilling and hard/semi
drought transitions now match 58 compiled full environmental source cases.
The site-memory/environment/cohort proposal chain validates PFT mapping and
conditional moisture-to-leaf-carbon AD (131 focused tests total). Serial
reductions and reference division order prevent threshold-side FP64 flips.
Source fixed-window patch summaries now retain the last completed 24-hour
mean, cold offsets and extrema. Eight compiled source sequences cover 309
snapshots. The single-patch environmental host composes accepted records,
final soil/root/upper-canopy inputs, site and cohort phenology and allocation;
it defers midnight next-step optics until after dynamics and selects the
whole checkpoint atomically. Component/state/environment selection: 93 CPU
FP64 checks pass. A 48-record coupled environmental day also passes, with
post-dynamics geometry and whole-state calendar-error rollback; details are in
[running_summary.md](running_summary.md). Living-tissue losses now route to
persistent fragmenting leaf/root/CWD pools with source DBH/chemical/root
partitioning and old-pool fragmentation. The soil boundary maps patch area,
chemistry and soil/decomposition layers with explicit units. Fifteen compiled
litter cases, six compiled boundary cases and broader checks pass (27 litter/
soil tests); checkpoint guards also cover held soil flux. A coupled 48-record
environmental/litter day passes, including independent plant/litter/soil-export
carbon and physical journals plus calendar/fragmentation-error rollback.
The broader carbon/phenology/growth/litter/checkpoint selection passes 230
CPU FP64 tests (69.04 seconds); full-suite and historical validation remain open.
The litter-enabled full-day AD/finite-difference check also passes
(1278.33 seconds), through the accepted physics, site/cohort phenology,
allocation and persistent litter state. This is conditional active-branch
AD and a compilation/validation cost, not a long-run throughput benchmark.
See [litter.md](litter.md). Next complete actual soil decomposition and
remaining seed/mortality litter sources, starvation/
mortality, seed/recruitment and cohort/patch processes. These remain required
before constructing the full cold-start vegetation trajectory.

The litter work uses the domain layout: persistent fragmenting
leaf/root/CWD pools in `state/litter.py`, pure turnover-to-litter and
fragmentation kernels in `biogeochem/`, and soil-boundary mapping in
`driver/soil_bgc_flux.py` transaction. Follow `EDPhysiologyMod:CWDInput`,
`CWDOut` and `PreDisturbanceIntegrateLitter`, then
`FatesSoilBGCFluxMod:FluxIntoLitterPools`. Retain cohort density, woody versus
grass routing, PFT chemical fractions, root depth distributions and fuel
size classes explicitly. Fragmentation draws on the previous fragmenting
pools; new tissue loss must not become instantaneous soil decomposition.
Keep source kg/plant/day, kg/patch-m2/day and g/soil-m3/s conversions at
named boundaries, with independent mass journals. Seed and mortality
receipts join this interface as their processes are ported; do not silently
drop them or reset daily receipts before their persistent destination commits.

For the next soil work, pinned CTSM's `namelist_defaults_ctsm.xml` selects
`CENTURYKoven2013` for FATES (unless FATES-SP). Use this as a documented
reconstruction default, not proof of the unarchived historical ELM setup.
Port `SoilBiogeochemDecompCascadeBGCMod` temperature/moisture/depth/oxygen
scalars and cascade definitions, then potential/actual fluxes and carbon
state updates with the held FATES litter boundary. Preserve the source
normalization of Q10 to the CENTURY response at 15 C; the default does not
simply use an unnormalized Q10 or the CENTURY temperature curve.
The HLM soil-BGC water potential is a distinct boundary: its producer in
`HydrologyNoDrainageMod` uses liquid saturation floor .001, converts with
-9.8e-6 to MPa and bounds the result to [-15,0] MPa. Do not feed the phenology/
root-extraction matric suction in mm directly into this calculation (some
downstream comments misleadingly label its thresholds mm). Audit actual
parameter-file units and selected vertical-soil/methane/anoxia/spinup options
before composing the full soil driver. FATES handles CWD fragmentation;
the soil cascade must not fragment that same CWD a second time.
The soilpsi producer and selected vertical environmental scalar kernel are
now ported with 12 compiled CTSM source cases and 15 passing CPU FP64 checks,
including conditional water-to-decomposition AD and batching; see
[decomposition_scalars.md](decomposition_scalars.md). The endpoint scalar
kernel is not yet wired into the daily host: first establish source scalar
call/hold timing, complete rate constants/cascade definitions and soil-pool
flux/state updates, and map actual file parameters.
Selected six-pool/eight-transition CENTURY/FATES coefficients, per-second
rates, potential/actual carbon fluxes with explicit N limitation, and the
serial carbon-source vector now pass 16 CPU FP64 checks with 12 compiled
source cases. Source increments still need concurrent vertical transport;
reaction-only candidates do not establish the full soil update. See
[decomposition.md](decomposition.md).
The 16-check selection also covers physical liquid water -> MPa potential ->
environmental scalars -> rates -> carbon candidate AD versus finite differences.
These component checks do not establish closed soil-N/transport parity.
Potential-N demand, the initial single-mineral competition branch, main
CENTURY/non-FUN NH4/NO3 competition and selected organic/mineral N reaction
sources are now ported. Fourteen compiled potential/competition cases,
15 split-competition cases and 10 reaction-source cases cover their source
formulas/order, including equality, weighted caps, supplementation, gas
accounting and C/N pipeline gradients. Flux validity is distinct from
reaction-candidate positivity, so the concurrent transport stage can use
valid source increments without committing a negative intermediate.
See [decomposition_nitrogen.md](decomposition_nitrogen.md).
The combined carbon/phenology/growth/litter/decomposition/nitrogen selection
passes 310 CPU FP64 tests (70.26 seconds), including the new source/candidate
validity distinction. Full-suite, full-soil and historical validation remain open.

The pinned defaults explicitly require NH4/NO3 cycling (not just the simpler
single-mineral branch), with FUN off for FATES and `suplnitro=ALL` for
carbon-only PARTEH. Preserve supplementary NH4 as a mass import in the
reconstructed mode. These defaults do not recover the historical ELM
configuration. Potential nitrification/denitrification and N2/N2O calculations
now match 17 compiled complete-body source cases. The selected C12 reaction
driver composes scalars, potential HR/N demand, gas potentials, NH4/NO3
competition and actual C/N source increments, preserving old-stock/deferred-
input ordering. Twenty-one gas checks and six connected reaction checks pass,
including physical/chemical journals, mode controls and conditional AD; see
[nitrification.md](nitrification.md) and [soil_reactions.md](soil_reactions.md).
The combined focused selection passes 337 CPU FP64 tests (74.67 seconds).

Pinned defaults also enable `use_lch4` for this soil configuration, and
`controlMod` sets decomposition anoxia to the methane flag. Keep the
decomposition oxygen-stress field distinct from gas-potential oxygen
consumption/concentration. The reaction assembler follows that control by
default and requires those upstream fields, rather than silently disabling
anoxia. Methane/O2 production/evolution, transport and cold initialization
remain required for the default reconstruction; synthetic oxygen only
validates isolated components. Concurrent organic C/N transport now matches 18 compiled source cases,
including the actual ghost geometry, source epsilon, cryoturbation and
sequential bedrock fold. An atomic reaction–transport stage uses source flux
validity rather than reaction-only positivity, checks shared geometry and
closes independent C/N journals. It exposes the shallow-bedrock stencil
numerical exchange separately from physical exports and respiration; see
[organic_transport.md](organic_transport.md). The combined soil component
and stage selection passes 138 CPU FP64 tests (29.98 seconds), including
nine connected stage tests; this does not replace full-suite/replay validation.
Default nitrate leaching and linked C/N precision control are now assembled
in an atomic selected soil checkpoint, including persistent truncation sinks,
post-drainage water inputs and separate numerical mineral imports. Seventeen
complete-body leaching/state-update and seven precision-control compiled cases
cover these source operations; see [soil_biogeochemistry.md](soil_biogeochemistry.md).
Optional fast nitrate movement is disabled by pinned default and remains
unported. The complete checkpoint now defers strictly sub-threshold mineral
roundoff to source leaching/precision, while standalone reaction–transport
remains strict; an actual limited-reaction residue verifies this path.
Methane/O2, cold state and full
host checkpoint coupling remain required. The complete oxidation-demand body
now matches 13 compiled methane cases; 22 checks cover source branches,
stoichiometry and conditional AD. This does not advance gas stocks or replace
the oxygen-limited transport solve; see [methane.md](methane.md). Selected
vertical FATES production now matches 21 compiled complete-layer-body cases,
and vertical redox memory matches four compiled sequential histories. Thirty-
five focused checks cover these, actual HR/potential-nitrification coupling,
units, batching and conditional AD (including the combined soil/methanogen
Q10 slope). Native SiteOxAere, non-lake ebullition and patch-cap/column
accumulation now match 17/12/3 compiled cases. Forty-four exchange checks
retain sequential porosity compounding, source Henry/diffusion constants,
patch limits before weighting, transpiration as a subset, pond-pressure
thresholds, supersaturation demands and conditional AD. Two-resource gas
competition/source/routing now matches 17 native cases; virtual oxidation,
old-state potential/new-state resizing and source checks match 15. Source
virtual-layer both-limited rejection is retained explicitly. A connected
production/exchange/competition/surface case closes CH4/O2 receipts.
Phase/storage/relative concentrations, soil/surface diffusivity and species
snow/legacy-pond resistance now match 22 compiled native cases. Thirty focused
checks include stock reconstruction, independent freeze-out/cold-diffusion
controls, snow topology/sentinels, source floors, batching and AD. Face
conductances, Crank–Nicolson bands/RHS, native solve/safeguards and flux
corrections now match 29 compiled cases; 34 focused checks include stock
journals and connected AD. Source audit confirms dtime_ch4=dtime and one
solve per zone (the declared iter is unused), so no diffusion substep loop
is required. Atomic zone transitions now connect all these kernels, with
six assembled checks including rollback and repeated-step AD. Two-zone
transactions now retain conductance handoff, native CH4-only physical/virtual
area mixing, explicit O2 area changes and first-step semantics. Fourteen native
inundation cases, sixteen focused memory/mixing checks and six connected
column checks cover these additions. Annual SOM/inundation history now
matches six compiled sequences, including skip-triggering-sample rollover,
overshoot reset and first-year semantics. Twenty-four selected cold gas fields
match original InitCold assignments. A checkpoint retains both zones, annual
history and lagged oxygen demand/stress atomically; eleven added checks cover
cold initialization, annual gradients/rollover and rollback. FATES patch NPP
statistics still need their own held-boundary producer. Inundation diagnosis,
water-table-index production, complete land cold state, gridcell first-step
synchronization, source NEE/offline policy, parameter mapping and accepted
host lag/clock coupling remain open. The pinned inundation default is
TWS_inversion. Its named coefficient/mesh files are now downloaded, and native
ESMF 8.9.1 bilinear site weights plus raw coefficient I/O/provenance are
verified. Eleven compiled jwt and five compiled TWS cases, six mapping I/O
checks and three connected gas checks cover diagnosis and gradients. See
[methane_hydrology.md](methane_hydrology.md). Selected soil/crop full-store
TWS production now matches nine compiled cases, including aquifer reference
subtraction, all ground/excess ice, plant/snow/surface stores and river
conversion. Eleven inventory checks and four gas/TWS transaction checks
cover signed storage, weights, cold InitHistory sentinel, prior-record
feedback, rollback and delayed-storage AD. See [water_storage.md](water_storage.md).
Full accepted physical/soil/vegetation/clock scheduling remains required; no
surface-water-fraction or instantaneous-TWS substitution was introduced. The expanded selected soil regression
passes 469 CPU FP64 tests (95.16 seconds); full replay remains unverified.
Full cold soil stocks, file mapping and host call/hold order remain required.

The next increment now connects soil reactions to methane using the previous
accepted oxygen checkpoint and this record's actual HR/potential nitrification.
A combined carbon-fate journal and atomic soil/gas selection are implemented.
An accepted-record wrapper also selects physical stores, clock and daily
buffers, rejects duplicate records and restores all stores on failure. Its
physical packets are controlled test inputs: the actual adaptive producer's
pre-drainage snapshot and the midnight vegetation/litter transaction still
need wiring. See [soil_methane.md](soil_methane.md). Next implement that producer
boundary, then environmental-day integration; full cold initialization,
demography, replay and long-run AD/performance remain substantial work.
The physical endpoint-to-water-storage adapter is now implemented with explicit
held plant/excess-ice/aquifer-reference fields and enthalpy-based snow phase
mapping. The current water solver combines vertical flow and drainage; its
intermediate state must not be relabeled as source pre-drainage state. Splitting
that source-order boundary remains required before reaction-driver wiring.
The selected groundwater path now has separate recharge/table preparation and
baseflow/drainage functions, retaining its real pre-drainage proposal in the
water-cycle diagnostics. Its groundwater-local boundary is implemented; full
snow/surface topology, non-aquifer paths and adaptive record scheduling still
need staging before it can supply the source host reaction snapshot.
The selected water-cycle groundwater path now places its local collapse and
unresolved-snow stages before baseflow, retaining a full pre-drainage state and
separate post-drainage surface routing. Heat/runoff and frozen-mass consumers
use the new routing receipt. The external source-snow topology wrapper,
non-aquifer drainage and accepted adaptive-record snapshot scheduling remain
the next staging requirements.
The external source-snow/source-groundwater path now defers drainage through
the thermal root, completes source topology/soil transfers, then drains once
with independent water/heat receipts and a retained full pre-drainage state.
Two real coupled checks cover conservation, slope-independent pre-drainage
fields and final-store derivatives. Post-topology groundwater pond freezing
still needs optical-memory staging and is explicitly rejected in this path;
non-aquifer and accepted adaptive-record scheduling remain open. Full original
host heat/phase ordering parity is not established by these tests.
The physical-to-soil/gas adapter now replaces prognostic template fields using
actual pre/post-drainage states, maps snow phase and complete leaching water,
and preserves explicit plant/atmospheric boundaries. A single-step accepted
record adapter connects this to atomic clock/carbon/soil/gas selection and
rejects multi-step or duration-mismatched packets. Its tests use actual water
physics and controlled clock/carbon packets; complete source host/adaptive
production remains required. Implement the separate non-aquifer
SubsurfaceLateralFlow bedrock-relative power-law/withdrawal/precision branch,
rather than relabel the legacy aquifer baseflow as that source path.
The non-hillslope soil/crop lateral water kernel is now ported, with twelve
compiled original-source cases, explicit watmin import/signed drainage credit,
source-invalid zero-porosity behavior, gradients/batching and held-temperature
energy receipts. See [lateral_drainage.md](lateral_drainage.md). Full non-aquifer
host table diagnosis, perched/lateral staging and surface/ice/energy routing
still need integration before this mode can drive accepted soil/gas records.
Non-aquifer preparation/staging now follows source PerchedWaterTable(previous
zwt) -> ThetaBasedWaterTable -> held topology boundary -> perched drainage ->
lateral drainage. Nine additional compiled theta cases establish threshold,
bedrock and first-layer conventions; the old perched fixture's promoted-real
threshold was corrected. The full-state stage routes excess liquid to surface
storage, exports ice and closes explicit energy/water journals. Vertical-flow
boundary selection, full topology/physical producer, inactive-aquifer policy
and accepted soil/gas record wiring remain required for this host mode.
The local water-cycle/land non-aquifer producer now enforces an impermeable
hydrologic bottom with matching bedrock, holds table diagnosis through local
topology, drains once and exports explicit solid/energy receipts. Completed
proposals feed the soil/gas and single-step accepted-record adapters. The
non-aquifer wa baseline is checked rather than invented or excluded. External
source-snow topology still needs deferred non-aquifer drainage; that wrapper
rejects this combination until staged. Full adaptive/midnight production,
general bedrock mapping and original heat-order parity remain open.
The external non-aquifer source-snow path is now staged: the thermal root
holds diagnosis without draining; topology completes; the new finish driver
drains once and closes physical/source receipts. A snowy accepted soil/gas
check also exposed and corrected gas snow allocation alignment in the physical
adapter (native active bottom slots versus physical leading slots). Full
adaptive/midnight production, general bedrock mapping and source heat-order
parity still remain required.
Adaptive non-aquifer source scheduling now retains the last accepted deferred
boundary separately from rate integrals, holds initial table metadata across
physical substeps, and drains once at full source duration. Record-mean runoff,
whole-record budgets and a source receipt gate multi-step BGC acceptance.
Tests use real implicit physics with rejected trials, two accepted 900-second
steps and one 1800-second drain, plus controlled clock/carbon packets. See
[adaptive_biogeochemistry.md](adaptive_biogeochemistry.md). Full evolving
snow/vegetation callback wiring, optical/refreezing/carbon receipts, midnight
dynamics and aquifer-mode adaptive scheduling remain incomplete.
The evolving vegetation example now wires optional non-aquifer drainage into
real leaf/carbon, source-snow/refreezing and optical/SW record production. It
defers through topology and adaptive steps, drains once, then prepares optics
and clock with restored vegetation-rate shapes. A resolved-snow fixture
exercises the actual record packet; synthetic parameters/forcing and held
soil/gas plant boundaries do not establish historical/site replay. Complete
environmental-day/midnight integration and real root-respiration/NPP boundary
producers remain required.
The source FATES respiration-hold/root export producer is now implemented
from actual daily-budget proposals, with four compiled original export cases,
new-cohort/uninitialized semantics, gradients and an optional validity-gated
soil/gas record boundary. See [fates_gas_boundary.md](fates_gas_boundary.md).
Publishing that hold in the complete midnight checkpoint and feeding real
cohort counts/root profiles remain required. Source patch NPP uses PARTEH net
organ allocations despite its annual-style field names; its producer must
not be replaced by instantaneous photosynthetic NPP or a generic annual mean.
Respiration holds now share the environmental-site checkpoint and its atomic
midnight commit. The daily example derives them from the completed daily
budget before final optics/litter acceptance; failed daily commits restore
old holds. Thirteen focused checkpoint/root tests pass. The extended full-day
environment/litter/AD regression passed (one test, 1676.67 seconds), including
hold publication and full rollback. It validates the prototype day grouping,
not pinned source daily-phase parity. Per-record root export from committed holds and
PARTEH net-organ NPP receipts still need host wiring.
The selected C12 net-organ receipt and patch NPP export are now implemented
separately from publication: phenology/aging/allocation transport is retained,
turnover/grazing losses excluded, and net plus pending carbon closes against
the budget. Four compiled FATES export cases plus stage/gradient tests pass.
Full midnight NPP checkpointing and methane patch-boundary wiring remain open.
Patch NPP now has a capacity-preserving signed environmental checkpoint and
an optional validity-gated methane patch boundary. The single-patch daily
example prepares its export from actual organ receipts; 27 focused tests
cover source export, daily rollback and soil/gas coupling. The completed
full-day hold/AD regression predates this NPP branch, so fresh full-day NPP
validation and complete per-record environmental BGC scheduling remain open.
Source-order audit found a scheduler correction required before full BGC
assembly: the daily gate is TOD==source dtime (first step). A corrected audit
traces current carbon accumulation to CanopyFluxes/wrap_accumulatefluxes,
BEFORE dynamics; the late UpdateAccVars is fire-only. The prototype
does not establish that phase parity. Soil uses previous litter, but methane
can use newly published daily respiration/NPP in the same source record. An
exact gate matches seven compiled cases (two tests). See
[source_record_order.md](source_record_order.md). A new carbon-phase state
machine includes current flux, explicit cold partial windows without rescaling,
steady shifted 24-hour windows and atomic reset/rollback. Ten phase/gate/carbon
tests pass. Wire that phase into actual dynamics/BGC/optics before host-parity
claims; do not implement the earlier mistaken delayed-accumulation plan.
The phase adapter now invokes actual daily turnover/allocation with the real
cold partial coverage, retaining raw accumulated fluxes and daily turnover
rates. Thirty-seven phase/NPP/phenology tests pass, including publication of
holds from this budget. The NPP-enabled full prototype-day/AD regression is
running separately; the previous hold-enabled day passed in 1676.67 seconds.
The NPP-enabled full prototype-day/litter/AD regression subsequently passed
in 1269.65 seconds; its midnight grouping remains a prototype schedule.
Actual source-phase environmental summary/BGC/optics wiring remains open.
Source record preparation/selection now joins carbon phase, once-per-record
temperature summaries and actual site-phenology inputs. It keeps completed
temperature means distinct from the first-step-inclusive carbon window,
rejects duplicate summary updates, and holds daily fields on non-gate records.
Seventeen record/checkpoint/phase/cohort tests pass. See
[source_environment_record.md](source_environment_record.md). Assemble these
with actual physical, cohort/litter, BGC and optical callbacks in the complete
source-phase runner; the record validity flag alone is not that runner.

The source record assembler now connects these interfaces with one final
selection for site, source carbon phase, soil/gas checkpoint and window ledger.
It enforces old carbon-litter/new respiration/NPP ordering and retains the
pre-reset ledger as a receipt. Controlled assembly tests cover shifted windows,
late rollback and gradients. This is orchestration infrastructure: bind actual
physical, daily cohort/litter, optical and site-specific BGC/root/N inputs next.
Controlled callbacks are not a substitute for that scientific integration.

On 2026-11-17, added the actual single-patch source daily vegetation producer:
site/cohort phenology, source-window allocation, persistent fragmenting litter,
soil carbon export and respiration/NPP publication with a carbon journal.
Unresolved allocation cannot be discarded on daily reset. The source-phase
example binds it to actual physical and optical producers; explicit soil/gas,
nitrogen litter and matching grid/patch inputs remain required. Validate this
binding as a complete trajectory before extending to general demographics.
The actual daily producer and its assembler publication/rollback passed with
adjacent tests: 26 tests in 52.93 seconds on CPU FP64. The full physical/BGC
example binding remains unverified; configure matching complete gas/root/
decomposition grids and explicit nitrogen inputs for that integration next.

Preserve source diagnostic slopes separately from AD mass derivatives and
keep tiny/uncommitted carbon explicit. Do not reset buffers before the full
selected daily transition is committed. Extend phenology decisions and litter/
soil routing, then starvation/mortality, recruitment and cohort/patch changes.
These remain required for a complete cold-start vegetation trajectory.

Use pinned `FatesAllometryMod`, `PRTAllometricCarbonMod` and host daily ordering
as authorities, with generated fixtures and independent whole-plant journals.
Remaining multi-patch/bare-canopy host generalization and full cold initialization, full grazing parameter mapping, seed/mortality litter sources and soil BGC state updates,
general canopy structural transitions and demographic dynamics are mandatory for full replay. Full nine-cycle
spin-up still needs versioned cold-start vegetation pools, checkpointing,
monthly accumulation and historical evaluation.

Retain a separate physics work package for source layer-temperature
initialization with an explicit energy ledger, internal snow-layer rules,
event convergence/accuracy and remaining overlap boundaries. Bounded event
refinement supplies conditional-grid gradients, not exact event-time
derivatives. Fractional infiltration/runoff and snow radiative aging remain
required where the selected fidelity configuration uses them. The coupled
groundwater path preserves source boundary-update semantics with explicit
table diagnostics and independent storage/heat ledgers. Keep deep/shallow/
crossing-table, impermeable and fixed-vegetation FATES trajectories as
regressions. Source diagnostic behavior does not establish original host
solver/ordering parity.

Extend gradients through supported active branches; never accept failed
proposals by clipping or suppressing unmet demand. Measure MacBook throughput
and long-run gradient memory before promising spin-up runtime or full-trajectory
backpropagation. Vegetation dynamics, replay and long-run validation remain
substantial; staged carbon allocation
now has a short coupled heat/water baseline; wider vegetation processes
and long-run validation remain.

Atmospheric recipes and historical longwave/CO2 choices remain configuration
work; parameter column/member mappings remain unresolved. See
[subsurface.md](subsurface.md),
[coupled_land.md](coupled_land.md),
[hydrology_and_phase.md](hydrology_and_phase.md),
[soil_column.md](soil_column.md), [surface_and_forcing.md](surface_and_forcing.md)
and [canopy_energy.md](canopy_energy.md). MacBook throughput, long-run gradient
memory and historical ELM agreement remain to be measured.
