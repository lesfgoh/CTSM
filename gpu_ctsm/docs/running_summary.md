# Patch temperature summaries and daily environmental transactions

`biogeochem/running_summary.py` ports the fixed-window branch of pinned
`FatesRunningSummMod`. `initialize_fixed_window` and `update_fixed_window`
return proposals with validity flags. They expose the last **completed**
window's mean/min/max; partial windows do not replace reported statistics.
The initial value participates in the first window's extrema. Completed
windows reset their current extrema to ±HUGE(real64), matching source.
Cadence must divide the period and startup offsets must align to cadence.

Patch `tveg24` has period 86400 seconds, initial value 288.15 K, and offset
equal to current time of day. The extracted Fortran fixture contains eight
sequences and 309 initialization/update snapshots, with revision/compiler
and source hash recorded. Tests include incomplete windows, offsets, reset,
batching and complete-window AD versus finite differences.

`state/vegetation.py:VegetationMemory` retains the last accepted canopy
temperature and its summary independently of lagged conductance and canopy
snow diagnostics. The example's adaptive substeps update endpoint temperature
only through accepted physical proposals. `update_record_temperature` updates
the summary once per completed host record, using that endpoint, and rejects
a duration inconsistent with its configured cadence. Failed optical commits
restore this memory along with the physical checkpoint.

`driver/phenology.py:initialize_environmental_site_memory` attaches source
patch/site startup memories to explicitly supplied physical and cohort states.
It requires initialized cohort phenology and refuses to reset existing summary
state. It does not construct missing soil or plant pools. Restart loading
must restore the entire `state/environment.py:EnvironmentalSiteState`.

`examples/environmental_day.py` composes a single-patch synthetic daily host:

1. Advance accepted physics, fixed-window temperature summaries, carbon and
   water/heat/shortwave receipts through the preceding host records.
2. Complete midnight physics and its running-summary proposal.
3. Update site date/histories from the completed mean, upper-stratum canopy
   footprint, final soil state, and explicit PFT root profiles/depth bounds.
4. Propose environmental/cohort phenology, grazing (when supplied), turnover
   and allocation, retaining all litter and pending carbon receipts. Optional
   litter routing updates persistent fragmenting pools and the held soil flux.
5. Prepare next-step optics from the **post-dynamics** plant state, advance
   the real clock once, and check independent daily conservation journals.
6. Commit all physical/site/cohort/summary/clock/litter/held-flux fields together, or restore
   the entire initial checkpoint.

This ordering follows `clm_driver.F90`: `WrapUpdateFatesRmean`, daily
`dynamics_driv`, then `SurfaceAlbedo`. The older `advance_clocked_day`
synthetic experiment performs allocation after every optical commit; use
the environmental path for this midnight ordering. The external calendar
supplies the dynamics-call day of year, which may differ from the forcing
window's date. Continuous model dates and histories survive forcing recycling.
The record duration is explicit (1800 seconds by default; 3600 supported by
the interval interface), with exactly one midnight-aligned day required.

Validation on CPU FP64: **93 component/state/environment tests pass**
(20.28 seconds). A separate **48-record coupled day passes** (145.82 seconds),
including partial drought shedding, site/summary state, post-dynamics next
leaf-area geometry, independent carbon/water/heat/shortwave journals, and
whole-state rollback for an invalid dynamics-call date. This test uses an
explicitly constructed checkpoint to trigger shedding, not an archived
historical restart. The later litter-enabled full-day extension also validates
environmental/physical/allocation/litter AD versus finite differences
(1278.33 seconds); see [litter.md](litter.md). Hourly forcing replay and long-run
AD remain unvalidated. These validation times are not throughput benchmarks.
The existing cold host-record acceptance/optical-rollback compatibility check
also passes (65.71 seconds); 95 distinct focused checks pass across these
selections. The latest scalar checkpoint guards and summary selection were
rechecked with 14 passing state/summary tests. This is not a full-suite rerun.

Current scope is one patch with fixed cohort/stratum capacities and synthetic
traits. Explicit canopy-free handling, source parameter-file mapping, full
cold physical/cohort initialization, soil decomposition, seed/mortality routing, demography, calendar/
forcing replay and long-trajectory gradients remain unfinished. A cold memory
initializer does not establish the historical spin-up initial condition.
See [litter.md](litter.md) for the persistent pools and soil-boundary extension.

## EMA and demographic patch histories

`biogeochem/exponential_summary.py` now implements original moving-EMA
InitRSumm, UpdateRSumm, FuseRSumm and CopyFromDonor. Unknown histories retain
index-zero NaN means and unused extrema. First accepted samples replace
unknown means; startup weights ramp as 1/index and cap at 1/n_mem. Fusion skips
unknown donors, copies initialized donors into unknown recipients, otherwise
weights means and keeps the larger clock index. EMA clocks may differ;
globally configured definitions must match. Unused NaN extrema and unknown
means are masked before differentiated arithmetic. Invalid proposals restore
the complete recipient state.

`demography/patch_history.py` carries fixed-day temperature, EMA acclimation
and long-term temperature, per-PFT fixed-day water stress and optional TRS
PAR/moisture histories. Source Create defaults retain time-of-day offsets for
fixed windows but start EMA histories at index one. CopyPatchMeansTimers
copies complete donor histories, including differing fixed-window positions;
fusion uses the distinct fixed/EMA rules. Any late clock failure rolls back
the complete history bundle. TRS history support does not establish complete
TRS regeneration dynamics or full host-state initialization.

The complete original EMA procedures are compiled into native fixtures:
five initialization/update sequences, eighteen fusion cases and four copies.
The combined selection passes **56 tests in 8.93 s** on 2026-11-19
(`build/patch_history.xml`), with zero failures/errors/skips. It includes
existing fixed-window references, actual patch-pair integration, late TRS
clock rollback and reverse derivatives through NaN sentinel histories. Full
cohort/patch host assembly and historical replay remain unfinished.
