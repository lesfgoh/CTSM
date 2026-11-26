# Site phenology histories, transitions and cold initialization

`state/phenology.py:SitePhenologyState` carries the site date, ten-day
temperature/PFT moisture histories, cold/drought statuses and dates,
chilling/GDD counters and PFT elongation. JAX moisture history layout is
`(...,PFT,day)` with newest day first, transposed from source day/PFT storage.

`cold_site_phenology(pfts,start_day_of_year)` reconstructs the pinned
`EDInitMod` non-restart defaults, returning state and a calendar-valid flag.
Model date is zero, GDD 30, chilling/cold-day counters zero, cold status
notcold, drought status moiston, elongation one. Cold/drought on dates are
`100-start_day_of_year`, off dates `300-start_day_of_year`, elapsed counters
zero. Temperature history is zero degC, liquid-volume history .5 m3/m3 and
suction history zero mm. These are source startup memories, not measured
soil or canopy state. This does not initialize vegetation/cohort leaf status,
soil, canopy stores or the patch running means.

`biogeochem/phenology_memory.py:update_phenology_memory` ports
`FatesCumulativeMemoryMod` date -> thermal -> moisture ordering:

- Advance the continuous simulation date by one daily call.
- Weight source patch 24-hour running-mean vegetation temperatures by current
  total-canopy area, then convert K to degC. If total area <= 1e-30, use the
  oldest/first patch temperature. Zero-weight unused patch payloads are safe.
- Shift ten-day histories without replacing startup entries by a shorter mean.
- Use supplied source PFT root profiles, exclude the top layer, and select
  `max(2,min(soil upper bound,max_rooting_depth_index))` soil layers.
- If below-top root mass <= 1e-30, overwrite scratch root fraction in layer
  two with one and set its denominator to one, retaining other tiny weights.
- Liquid volume includes every selected root layer. Suction uses the actual
  value only for liquid volume >0 and temperature strictly >271.15 K;
  otherwise use the pinned -1,000,000 mm value.

The returned `root_scratch` is a diagnostic source scratch array. It can
sum above one because the excluded top-layer fraction is retained; do not
replace the physical uptake profile with it. Supplied root profiles are not
recomputed by an alternative root model here. Known site batch shapes should
be used when initializing the state (broadcast the start-day array).

This is a pure daily proposal. The host must update the source patch
`tveg24` running means once per accepted host record and commit site memory
once per accepted dynamics day with environmental/cohort phenology and
carbon allocation. Do not increment it during adaptive trials or after a
failed day. Those host running-mean/transaction connections remain open.

`tools/generate_phenology_memory_fixture.py` compiles extracted cold defaults,
thermal weighting/shifts, moisture shifts/weights and `check_layer_water`.
Its supplied root profiles and patch running means are explicit harness
boundaries; root allometry and environmental transition rules are not part
of this fixture. `fixtures/phenology_memory_reference.json` records hashes,
compiler and FATES revision. **15 tests pass** on CPU FP64 (2.63 seconds),
including 12 compiled cases, checkpoint-history preservation, repeated shifts,
batch/padding, strict thresholds, calendar offsets and conditional AD.

## Environmental transitions

`biogeochem/site_phenology.py:transition_site_phenology` now ports the full
environmental `EDPhysiologyMod:phenology` body before its cohort pool calls.
It consumes the already updated daily histories and date; it does not
increment the date again. Cold coefficients/temperatures/day limits remain
explicit parameter-file inputs in `SitePhenologyParameters`.

Cold transitions preserve hemisphere-specific chilling/GDD resets (latitude
zero uses the southern branch), first-year autumn guards, startup future-date
correction, strict cold-day/on/off thresholds and sequential IF ordering.
The source lifespan condition uses days since leaf-OFF, despite its comment.
An ON transition can consequently be followed by nevercold in the same call.
The local cold-day count drives transitions, but source `site%ncolddays` is
not assigned here; its state field is preserved and the computed count is
reported separately. These quirks are not silently repaired.

Hard drought phenology preserves the ordered wet-annual, overdue, forced
minimum-off, lifespan and dryness branches. Semi-deciduous phenology
preserves the ten-day startup gate, lifespan/overdue forcing, recent flush/
abscission protections, strict .05 cutoff, partial shedding and date resets.
Threshold sign selects liquid volume or suction units. Lifespan is source
NINT of 365 times summed leaf-age lifetime capped at one year, including
ties and just-below-half behavior.

FP64 reduction order matters at these discontinuities. Histories/lifetimes
use serial reference reductions. A barrier on the constant divisor prevents
JIT replacing division by ten with multiplication by .1: that change was
observed to flip a drought status. Memory updates also retain source liquid
sum-then-divide versus suction per-layer division ordering. Barriers apply
only to constants; active-branch AD/batching remains covered.

`tools/generate_site_phenology_fixture.py` compiles the complete extracted
environmental control flow with supplied state, histories and explicit test
parameters. Debug writes are removed; physical formulas are retained.
The 58 cases include all habits, hemisphere/date boundaries, sequential cold
events, hard/semi branch priorities, exact and nominal moisture ties and
NINT boundaries. Source hashes, revision and compiler are recorded in
`fixtures/site_phenology_reference.json`.

## Site-to-cohort proposals and remaining host integration

`driver/phenology.py:prepare_site_phenology_day` composes memory/date update
then environmental transitions. `cohort_phenology_from_site` maps source
PFT drivers and traits onto repeated zero-based cohort PFT IDs, rejects
invalid active IDs or inconsistent habits, and supplies the existing cohort
status/target/flux proposal. It can serve as the daily carbon stage's cohort
callback. Site failure propagates into cohort and carbon proposal validity.

The combined environment/memory/cohort/flux selection passes **131 tests**
on CPU FP64 (24.24 seconds): 58 compiled environmental cases, multi-PFT/site
batching, repeated history-to-cohort mapping, independent carbon receipts,
invalid mapping propagation, and moisture-history-to-leaf-carbon AD versus
finite differences. These are component/proposal checks, not a new coupled
land trajectory or historical replay result.

The single-patch environmental example now maintains source accepted-record
`tveg24` summaries and proposes daily memory from final soil/root/area inputs.
It places daily dynamics before midnight next-step optics and commits site,
land, cohort and clock state together. See [running_summary.md](running_summary.md)
for its contract and scope. Do not reset these memories or continuous dates
when the 14-year forcing is recycled. Source cohort and environmental states
remain explicit restart state. Satellite phenology, full site initialization
and historical replay are incomplete. See
[cohort_phenology.md](cohort_phenology.md) for cohort/allocation contracts.
