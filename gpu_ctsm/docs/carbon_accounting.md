# Fixed-topology carbon accounting

The first `biogeochem/` kernels implement source storage-dependent respiration,
whole-plant maintenance, daily carbon buffers, growth-respiration accounting
and the storage-priority stage of carbon-only PARTEH. Explicit organ pools
now advance through maintenance turnover, aging and
phase-one repair/storage, phase-two target replenishment and optional
phase-three stature growth/reproduction. Source diameter
correction is available before allocation; canopy geometry remains prescribed.
Full allocation/growth, other phenological losses, recruitment/mortality and
patch/cohort operations are still required; see [vegetation_allocation.md](vegetation_allocation.md).

## Source and units

| Python component | Pinned local source |
| --- | --- |
| `storage_respiration_reduction` | `FatesAllometryMod:storage_fraction_of_target`, `LeafBiophysicsMod:LowstorageMainRespReduction` |
| `plant_maintenance_respiration` | `FatesPlantRespPhotosynthMod` parts VIII/IX and `RootLayerNFixation` |
| `accumulate_carbon_totals` | `EDAccumulateFluxesMod:AccumulateFluxes_ED` selected GPP/MR/fixation additions |
| `daily_carbon_budget` | `EDMainMod` daily growth tax and NPP before grazing/turnover |
| `allocate_storage` | `PRTAllometricCarbonMod:DailyPRTAllometricCarbon`, phase 1 section IV |

Cohort pools and carbon totals use kgC/individual. Cohort rates use
kgC/individual/s. Nitrogen fixation uses kgN with the same time convention.
Multiply cohort totals by plant density once to obtain kg/m2 ground; patch
leaf GPP from the existing canopy reduction already includes that conversion.
All temperatures are K. Root fractions cover only the hydrologic soil prefix
and sum to one. They are the source root distribution, not the normalized
water-uptake fractions after temperature/moisture stress.

`MaintenanceParameters` makes Q10, nitrogen stoichiometry, base respiration,
aboveground/branch fractions, fixation surcharge and woody status explicit.
The current path is carbon-only PARTEH: organ nitrogen is calculated using
stoichiometry. Dynamic CNP pools are not substituted into that calculation.
Crown reduction is supplied as the source mapping's fractional reduction;
the crown-damage index-to-reduction mapping remains separate.

## Respiration ordering

The source storage ratio uses the fully-flushed leaf-carbon target passed by
FATES, which is not necessarily PARTEH's storage target. The allometry helpers now supply `flushed_leaf` for this target; other
configurations can still pass it explicitly. Storage above its target
returns an unthrottled factor. Zero curvature and the exact linear endpoint
have explicit finite branch derivatives; interior evaluation uses `expm1`
for the equivalent source expression near curvature one.

Pass that factor into canopy cohort aggregation so leaf maintenance is
throttled there. The example's canopy preparation now accepts
`maintenance_factor`. `plant_maintenance_respiration` takes **already
throttled** cohort leaf dark respiration and does not apply the factor to
leaf respiration a second time. Nonleaf respiration uses the same factor
separately, as in FATES. Sapwood geometry, woody stem/coarse-root costs,
soil-layer Q10 weighting, fine-root maintenance, fixation surcharge and the
source temperature-dependent nitrogen-fixation cost are retained.

No extra drought throttle or loss of maintenance demand is invented. The
fixation cost contributes to carbon maintenance; the resulting nitrogen
flux is reported but nutrient allocation has not been implemented. Inactive
cohort payloads are sanitized before nonlinear calculations and return zero.

## Accepted substeps and daily buffers

`IntervalProposal.rates` is an optional fixed-shape PyTree. Supply a matching
`rate_template` to `evolving_interval_step`; template values are ignored and
only shapes/dtypes initialize zero integrals. Leading axes must match land
batch axes, with optional trailing cohort or other diagnostic axes.
`interval_proposal(output, forcing, rates=...)` attaches the selected rates.
The caller still combines every relevant process validity flag.

Only accepted physical advances add `dt * rates`. Rejected diagnostic trials
add nothing. Nonfinite rates or integrals invalidate the proposal. Returned
`integrated_rates` contains masses, not rates, despite retaining the input
PyTree's field structure. Failed/exhausted outer intervals still cannot be
committed, including their diagnostic partial carbon integrals. Conditional
accepted-grid gradients and rematerialization also apply to these outputs.

`state.carbon` defines rate/total containers and `DailyCarbonState` buffers.
Use `CohortCarbonTotals(*interval.integrated_rates)` and
`accumulate_carbon_totals(buffer, totals, interval.elapsed)` for already
integrated interval outputs. Do not multiply them by the interval again.
`accumulate_carbon` is the separate rate-times-duration convenience path.

Daily buffers record elapsed seconds and reject a day-boundary crossing;
callers must split integration at midnight and reset buffers only after the
daily transition is committed. With batched patch durations, explicitly add
a cohort axis before broadcasting. Inactive cohort buffers remain zero.
The source isotope and annual leaf-layer uptake accumulators are not ported
by these selected GPP/maintenance/fixation additions.

## Net carbon and staged allocation

The source daily growth tax is `grperc * max(GPP - maintenance, 0)`. NPP is
GPP minus maintenance and that tax. Negative NPP remains negative. The budget
reports the storage needed to fund it and `allocation_ready=False` when it
exceeds supplied storage. Accounting can be valid while starvation/mortality
handling is required; `valid` alone does not authorize allocation.

`allocate_storage` is a staging operator after priority leaf/fine-root repair.
It pays a deficit from storage, or allocates a source-weighted share of a
surplus toward the caller's already updated target. It returns remaining
carbon for later allocation and checks its transfer ledger. An unaffordable
negative balance produces an invalid proposal, not a clipped pool or
unrecorded carbon source. The operator is not the entire allocation sequence;
calling it directly on daily NPP skips source priority/turnover operations.
The synthetic day reports pre-allocation NPP, then advances turnover, aging
and diameter correction/all three allocation phases while retaining any
tiny pending carbon. It keeps canopy geometry fixed; structural feedback and
other daily vegetation processes remain mandatory before a full replay.

## Reproduction and validation

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_carbon_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/carbon_day.py --gradient
```

The fixture generator extracts source blocks into a checked Fortran program,
records source hashes/revision/compiler, and covers 21 cases: seven storage
throttles, four whole-plant maintenance/fixation configurations, four daily
growth/net budgets, five storage transfers and unequal-step accumulation.
The deficit beyond available storage is retained in the reference but rejected
by the Python transaction precondition. This is selected-expression parity,
not evidence of full daily PARTEH or historical ELM parity.

The earlier phase-one synthetic FATES day used 48 forcing records and 96 accepted land substeps.
Results in kgC/m2 ground were GPP 0.005841195275862061, maintenance
0.00022687348387604223, growth respiration 0.0014035804479965047, and
pre-allocation NPP 0.004210741343989514. Maximum water/energy residuals were
2.1194157540094238e-13 mm and 6.209116286805107e-6 W/m2. The noon interval
GPP derivative with respect to canopy-top Vcmax was 4.762936278456196e-6,
conditional on the supplied initial soil. It agreed with central finite
differences within the checked 0.5% tolerance. This is not a derivative
through spin-up or dynamically allocated vegetation.

Unit checks additionally cover masking, batches, local respiration/storage
and integrated-carbon gradients, rejected-trial exclusion, time-varying rate
integration, complete-day gating, negative NPP and explicit starvation
funding flags. Leaf/root/storage and woody targets, maintenance turnover,
diameter correction and all three carbon-only allocation phases now compose
as described in the vegetation and [growth](stature_growth.md) documents.
Structural feedback and wider vegetation dynamics remain unbuilt. No nine-cycle spin-up has been run.

Final focused validation passed all 38 tests in 53.02 seconds: carbon source
fixtures/accounting, optional-rate integration, existing interval controller
regressions, and bulk/padded coupled land intervals. The last full 314-test
baseline predates this carbon increment; it was not repeated. Source throttling
fixtures include a zero target and curvature above one, both supported by the
source law. The synthetic day now uses the allometric flushed-leaf target. Its current
phase-one outputs are recorded above. The phase-two results are recorded in
the vegetation document; current phase-three results are in the growth document.
