# FATES held respiration boundary

The source methane `root_resp` boundary is not instantaneous fine-root
maintenance respiration. `EDMainMod` annualizes the completed day's total
maintenance and growth respiration into cohort holds. The normal growth tax
is applied to positive GPP-minus-maintenance before grazing. Holds persist
until the next dynamics step while daily accumulation buffers are reset.

`FatesSoilBGCFluxMod` exports `(held MR + held GR) / 365 / 86400 * 1000`,
weighted by cohort count/site area, `(1 - aboveground allocation fraction)`
and the cohort root profile. It skips new cohorts. Input traversal is oldest
patch first and tallest cohort first, preserving serial accumulation. The
365 conversion belongs to FatesConstants and is distinct from the host-year
length used to annualize the holds. Counts are individuals; patch density
requires explicit patch/site area conversion before this API.

`biogeochem/fates_gas_boundary.py` implements a daily-budget hold proposal and
this export. Unknown cold holds have explicit uninitialized masks. New cohorts
may skip those payloads, including NaNs; a mature cohort with no valid hold is
invalid. The proposal must join the complete midnight transaction before its
state is published. It is not refreshed by each physics substep/record.

`SoilMethaneRecordInputs.root_respiration_boundary` optionally supplies the
export with its validity receipt. It replaces the independent gas template's
root respiration and gates the whole physical/clock/soil/gas transaction.
Failed export validity cannot advance history even if gas numerics alone pass.
The default remains explicit held template inputs for existing component tests;
full environmental-day/cold/cohort integration is still required.

The reference generator extracts the original root_resp assignment and FATES
constants, compiling four cases with gfortran (including new-cohort exclusion
and site-area scaling). Tests also cover daily-budget publication, unknown
holds, gradients and coupled oxygen demand/rollback.
On 2026-11-10, **19 CPU FP64 tests passed in 32.55 seconds** across this
producer, atomic biogeochemical records and soil/methane coupling. Eight tests
cover the new boundary, including all four compiled reference cases. These
focused checks do not establish full midnight or historical replay completion.

NPP patch fields need a separate producer. Despite `annavg`/`annsum` names,
the pinned export explicitly uses current PARTEH net organ allocations and
states that it does not time-average them. Do not substitute current GPP-minus-
maintenance, a generic rolling annual mean, or root respiration for those
fields. Mapping actual net-allocation receipts, the hold's midnight checkpoint,
cohort transitions and final source scheduling remain work for the full model.

`EnvironmentalSiteState` now carries an optional initialized respiration-hold
checkpoint. `initialize_environmental_site_memory` accepts explicit cold or
restart holds with matching cohort capacity. The environmental-day example
prepares the new hold from its actual completed `stage.budget`; publication
goes through `commit_environmental_site` with plants, physical state, clock,
phenology and litter. Invalid dates, litter, optics or other daily checks
restore the old hold with the entire checkpoint. Initialized fields cannot
silently disappear or change capacity. Unknown/new-cohort payloads retain
their explicit initialization masks.

Thirteen environmental-checkpoint/root-boundary tests passed in 15.21 seconds
on 2026-11-10. They include a completed daily-budget publication and exact
whole-state rollback for invalid hold data or failed daily acceptance. The
full environmental-day/litter/gradient regression has also been extended to
initialize holds and compare published MR/GR against the computed midnight
budget; it passed (one test, 1676.67 seconds), including the full gradient and
litter/failed-day checks. This run predates the optional NPP branch and uses
prototype day grouping, not source-phase scheduling. Feeding committed holds plus
actual cohort counts/profiles into each host BGC record remains required.

The separate `biogeochem/fates_npp_boundary.py` producer now maps explicit
net-organ receipts to signed patch above-/below-ground NPP and source
annualized NPP, without time averaging. For the supported C12 carbon-day
stage, its receipt combines phenological internal transfer, leaf aging and
allocation transport; turnover and grazing remain excluded. It closes net
allocation plus pending carbon against the daily net budget. This stage
diagnostic does not certify that pending seed/allocation work is finished.
Four compiled original FATES partition/export cases and two stage/gradient
checks pass (six tests, 3.43 seconds). Publishing NPP with the full daily
checkpoint and wiring those patch fields into methane remain required.

Patch NPP now shares the optional environmental-site checkpoint. Its signed
fields and annualization relationship are validated, capacities must remain
fixed, and daily failure restores the old export. The single-patch fixed-
topology environmental example prepares it from actual net-organ receipts
with its explicit unit-area patch/count convention. General patches and new
cohorts must supply their source areas, counts and isnew state instead.
`SoilMethaneRecordInputs.patch_npp_boundary` replaces all three methane patch
NPP inputs with the committed source export and gates complete record
acceptance. No generic annual-history average or clipping is introduced.

On 2026-11-10, **27 checkpoint/NPP/root/soil-gas tests passed in 77.95 seconds**,
including invalid-export rollback and independence from unrelated template
NPP. The completed environmental-day/litter/AD run predates
this optional NPP branch. A fresh full-day NPP integration check and actual
per-record environmental BGC orchestration remain required; focused tests do
not establish those end-to-end requirements.
After the hold-enabled full-day regression passed, a fresh full prototype-day
run was started with NPP initialized and checked against the actual allocated
carbon budget. That NPP-enabled day/gradient result is pending; the previous
run does not establish validation for this branch.
