# Cohort leaf-on/off decisions and persistent targets

`biogeochem/cohort_phenology.py` ports the carbon-only cohort logic in
`EDPhysiologyMod:phenology_leafonoff`. It consumes explicit site/PFT cold
status, drought status and elongation drivers; it does not derive those
drivers from temperature/moisture/date memory yet.

`CohortPhenologyParameters` maps habit, woody flag, cold-size threshold,
root/stem drop fractions and flushing fraction onto cohorts. Source habits
are evergreen (1), hard cold-deciduous (2), hard drought-deciduous (3) and
semi drought-deciduous (4). Cohort statuses are off (1), on (2) and shedding
(3). All flags use integer arrays; inactive metadata can use sentinels.

The source branches retain:

- Strict grass diameter `>` cold-size threshold for cold shedding.
- Cold nevercold/iscold versus notcold and drought time/moisture/partial
  status gates, with status updates computed from the preceding status.
- Root/stem elongation `1-(1-leaf elongation)*relative drop fraction`.
- ON status even when storage <= 1e-30 or all deficits are zero.
- Source storage transfer cap .9 and deficit denominator including all four
  organs, even when woody plants subsequently skip stem operations.
- Sequential application of fractions to remaining storage and partial/full
  shedding from target/current mass ratios.

The allometry callback receives safe diameter, leaf/root/stem elongation
and an active mask, and returns source `GrowthTargets`. Pass that mask into
the allometry kernels to sanitize inactive parameters. The controller does
not approximate targets by scaling arbitrary existing masses. The returned
plan is arrays only; `leaf_onoff_inputs` builds the fixed static operation
structure inside `cohort_phenology_step`, which returns a pure status/pool/
receipt proposal with combined validity.

`CohortPlantState.phenology` optionally carries `CohortPhenologyState`.
Initialize this explicitly before compiling a trajectory; no cold-start
status is guessed. Growth preserves metadata through all allocation paths.
`carbon_day_stage(...,cohort_phenology=callback)` invokes the proposal before
the daily budget, then carries updated status/elongation into diameter
correction and target preparation. Prescribed operations and a cohort
callback are mutually exclusive. Updated status/elongation must be consumed
by allocation callbacks: the vegetation example does so, including source
off/shedding storage allocation rather than stature growth. Its clocked-day
API forwards the callback and commits metadata with plant/land/clock state.
Use `stage.total_litter` and consume receipts only after the outer commit.

`tools/generate_leaf_onoff_fixture.py` compiles source decisions, elongation,
deficits and operation order, with extracted C12 drop/flush statements.
The 23 controlled cases include all habits, status transitions, strict size
boundary, absent/tiny storage, zero deficits, all grass organs, partial
shedding and woody stem-deficit dilution. Allometric target values are
supplied by the harness; this is not a compiled whole phenology/allometry
model. Fixture metadata records source hashes, enums' source files, pinned
FATES revision and compiler.

The combined cohort/flux/grazing/vegetation/growth selection passes **137
tests** on CPU FP64 (39.95 seconds), including real-allometry conditional AD,
mixed woody/grass/inactive batches, and a shed-then-flush sequence through all
allocation phases with persistent status and outer carbon conservation.
The coupled 48-record controller test also passes (143.11 seconds): two
cohorts take partial-shedding/evergreen paths, metadata survives all
allocation phases, and independent daily carbon/water/heat journals close.
This check uses supplied site drivers and explicit test parameters.

Source cumulative/date memory updates and site cold defaults are now ported;
see [site_phenology.md](site_phenology.md). Environmental `phenology`
transitions and explicit site/PFT-to-cohort proposals are also ported.
Source running means and the single-patch daily host are now wired with
midnight dynamics before next-step optics; see [running_summary.md](running_summary.md).
Living-tissue chemical routing and persistent fragmenting pools are available
in [litter.md](litter.md). Full cold initialization, satellite phenology, broader structural
transitions, nutrient elements, soil decomposition, mortality/demography and
historical replay are also incomplete. This is not a complete seasonal cycle
or proof of historical ELM host parity.
