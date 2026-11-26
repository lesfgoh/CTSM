# Source environmental record transaction

`driver/source_environment_record.py` joins the source carbon phase with the
record temperature summary, site-phenology inputs and environmental selection.
It expects a completed, uncommitted physical interval with actual integrated
carbon rates. The interval must still carry the initial source summary;
already-updated summaries are rejected. Source clock and carbon-phase counters
must agree. The accepted record updates tveg24 exactly once before dynamics.

Temperature and carbon have distinct windows. Fixed-window tveg24 holds its
latest completed mean while accumulating the current window. At TOD=dtime,
carbon includes the current first step, but tveg24 still holds the preceding
completed temperature window. A 49-record test checks both cold and steady
gates with deliberately different current temperature/carbon samples.

The site-phenology helper consumes that completed mean and actual post-drainage
soil, with explicit patch temperatures/areas and root profiles. It does not
broadcast an unknown patch temperature or use the instantaneous canopy value.
The source carbon-day adapter supplies the corresponding actual carbon window
to turnover/allocation. The larger driver still must combine these proposals
with cohort phenology, litter routing, held exports, BGC and next optics.

The source environmental commit selects land/optical memory, plants, site
phenology, clock, initialized litter/respiration/NPP exports and carbon phase
under one flag. Daily fields cannot change on a non-gate record. Clock/date
increments, unchanged physical stores and the prepared summary are checked.
Capacity/validity checks for exports are shared with the prototype daily
transaction. BGC/optical validity must enter record_valid; their histories must
be selected with the same final flag in the outer complete checkpoint.

Seventeen source-record/checkpoint/phase/cohort-phenology tests passed in
11.69 seconds on CPU FP64 (2026-11-10). These include atomic rollback, duplicate
summary/clock rejection, holding non-daily plant fields and actual site-memory
updates. They are controlled record orchestration tests, not a full physical
site trajectory or the still-required source-phase environmental runner.
After adding the explicit patch-temperature capacity guard, all four source
environmental-record tests passed again in 4.73 seconds.

The NPP-enabled full prototype-day/litter/gradient regression passed in
1269.65 seconds on CPU FP64. Its midnight grouping is not evidence of
source-phase host parity.

`driver/source_record_runner.py` now assembles the record transaction through
explicit physical, daily vegetation, optical, BGC-input and root-geometry
callbacks. It prepares the source summary/carbon window, runs daily proposals
only at TOD=dtime, and sends OLD held carbon litter to decomposition while
sending NEW daily respiration and patch NPP to methane. It uses the actual
physical endpoint adapter and selects site, carbon phase, soil/gas history
and source-window ledger together. The ledger resets only after an accepted
daily gate; the returned window receipt preserves its pre-reset totals.

Assembly tests use controlled physical/daily/BGC callbacks and the actual
carbon accumulation, summary, export conversion and checkpoint selection.
They check 49 records across cold and steady gates, old/new export ordering,
duplicate/skipped records, late failures and accepted/rejected gradients.
They do not certify physical or biogeochemical parity. Binding all callbacks
to a complete configured site with actual cohort/litter dynamics and explicit
nitrogen litter remains required before calling this a full source-phase
simulation. No missing nitrogen or demographic fields are inferred here.

The assembler and adjacent source environment, carbon phase, daily gate and
physical/BGC record tests passed together: 20 tests in 20.80 seconds on CPU
FP64 (2026-11-10).

## Actual daily vegetation producer

`driver/source_daily_vegetation.py` prepares the selected single-patch daily
proposal from actual source-window carbon, completed tveg24, post-drainage
soil, site/cohort phenology and allocation callbacks. It produces fragmenting
litter, held soil carbon litter, annualized respiration and instantaneous
patch NPP, with a plant/litter/export conservation journal. Counts, area,
PFT mapping, roots and litter parameters are explicit. Unresolved allocation
and newly recruited active cohorts reject publication until their accounting
and demographic producers are connected. Its output is a proposal; only the
record checkpoint can publish it.

`examples/source_environmental_record.py` binds this producer to the existing
actual leaf/thermal/water/source-snow/deferred-drainage integration and next
optics, through `advance_source_record`. It requires an explicit soil/gas
checkpoint and BGC input builder; it does not substitute synthetic nitrogen
litter or fabricate a cold historical state. This example uses one unit-area
patch and the synthetic vegetated-land parameters. Gas grids, root profiles,
decomposition geometry and patch capacities must match explicitly. Binding
code alone does not establish an accepted full physical/BGC trajectory.

Validation on 2026-11-17: 26 daily-vegetation, source-runner, source-environment,
carbon-phase and soil-litter tests passed together in 52.93 seconds on CPU
FP64. The new daily tests use actual site/cohort phenology, allocation, litter
and exports. They check the cold partial budget without rescaling, carbon
conservation, finite-difference litter gradients, rejection of unfinished
allocation, and daily publication/rollback inside the source-record assembler.
In the last orchestration check physics and BGC are controlled; the new full
physical/BGC example binding still needs an accepted end-to-end record on a
matching gas/root/decomposition grid before historical replay.
