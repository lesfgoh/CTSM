# Source allometry, turnover and staged carbon allocation

`biogeochem.allometry` now supplies height, maximum leaf biomass, and
leaf/fine-root/storage targets. `biogeochem.woody_allometry` supplies
above/belowground wood, sapwood and structural targets. `biogeochem.diameter`
performs source diameter-consistency correction before allocation. `biogeochem.turnover` advances carbon-only
maintenance loss and leaf aging. `biogeochem.allocation.allocate_phase_one`
performs source priority repair followed by the storage operator;
`allocate_phase_two` replenishes targets in source order. The
`driver.carbon_day.carbon_day_stage` composes these daily stages and retains
unallocated carbon explicitly. An optional phase-three callback now adds
stature growth/reproduction; see [stature_growth.md](stature_growth.md).
Full daily vegetation dynamics is unfinished.

## State and units

`CohortPlantState` carries diameter in cm and `CohortCarbonPools` carries
leaf, fine-root, sapwood, structural, storage and reproduction carbon in
kgC/individual. Leaf pools end in a physical age-class axis; other pools omit
that axis. Leading axes can represent batch/site/patch/cohort. Fully broadcast
prognostic fields onto those axes before compiled scans; parameters may broadcast. All leaf-age
slots are physical classes of the selected static configuration: group PFTs
with different age-class counts separately. Masked cohort payloads are
sanitized before nonlinear computations; their pools/fluxes return zero.

Diameter can now advance through the host consistency correction. This
correction changes geometry to match existing biomass; it does not allocate
new carbon or implement stature growth. These are explicit
prognostic pool proposals, not initialization inferred from monthly means.
Cold-start vegetation construction and canopy geometry feedback remain work
for subsequent allocation/structure stages.

## Source allometry

Height modes 1–5 follow `h_allom`: O'Brien, Poorter, power, Chave and
Martinez-Cano. Maximum-leaf modes 1–5 follow `blmax_allom`: Saldarriaga,
uncapped power, capped power, diameter/height/SLA power, and grass
diameter/height power. The function inputs are the source parameters; in
height mode 4, p1 already includes the site E adjustment. No climate recipe
is inferred.

Model modes are static compilation choices. Compile closures or use
`static_argnames` for them; batch cohorts with the same model configuration.
Returned values include the source diameter derivative. At the exact cap,
the derivative is zero. The cap is the source `dbh_maxheight`, not a hard
upper bound on the plant diameter state. Maximum-leaf mode 2 remains uncapped.
Mode 1 preserves the source absence of carbon-to-biomass division. Modes
4/5 use the supplied source height and derivative; composing height and leaf
functions gives the corresponding total AD derivative.

`allometric_targets` requires the shared PFT diameter cap in the height/leaf
parameter objects. Trim, crown-reduction fraction and phenology elongation
remain explicit. Fine-root mode 1 applies trim, mode 2 does not; neither uses
crown damage. Storage mode 1 uses damaged/trimmed fully-flushed leaf biomass;
mode 2 uses untrimmed maximum leaf. Current leaf/root elongation does not
reduce the storage target. `flushed_leaf` supplies the respiration-throttling
target. Crown-damage class-to-fraction mapping remains outside this API.

### Woody targets and source diagnostic slopes

`woody_allometry` implements aboveground modes 1–5 and sapwood modes 1/2.
Aboveground wood is stem-elongated and crown-damaged; belowground wood is
stem-elongated but undamaged. Tree sapwood uses fully flushed, undamaged,
trimmed leaf targets and the source SLA/wood-density unit conversions.
Its mass is capped at 95% of damaged aboveground plus undamaged belowground
wood; its reported cross-sectional area remains uncapped, as in the source.
Saldarriaga mode 1 preserves its special structural target (aboveground mass
divided by aboveground fraction), rather than subtracting sapwood.

Grass sapwood preserves the source's second stem-elongation multiplication.
The source then overwrites its reported diameter slope without that extra
factor. `AllometricValue.derivative` retains the source diagnostic, while
JAX differentiates the actual mass expression. `legacy_slope_mismatch` marks
partial-elongation grass cases. Do not substitute this diagnostic slope for
an AD derivative or silently change the forward mass formula.

### Diameter consistency

`correct_diameter` follows `EvaluateAndCorrectDBH`/`ForceDBH`: increase diameter
only when existing structural carbon (woody) or total leaf carbon (nonwoody)
exceeds its target by more than 1e-9 kgC. Source Newton steps start at 0.9;
overshoots halve that factor, accepted steps reset it, and counter >200 is
failure. A bounded 201-slot scan supports reverse AD through the selected
iterations. A positive excess on a zero-slope plateau is explicitly
`unresolved` and invalid, even though the source silently exits its loop.
No pool carbon changes during this correction.

Pinned nonwoody ForceDBH uses leaf elongation initially but stem elongation
in trial leaf calls. This ordering is preserved and flagged by
`legacy_leaf_elongation_mismatch`; it is not silently repaired. Curve caps
and trial decisions make derivatives branch-conditional.

`prepare_allometric_allocation` corrects diameter and recomputes all targets.
Bind its parameters/static modes in a closure and pass that closure as
`prepare_allocation` to `carbon_day_stage`. EDMain places this after turnover
and leaf aging and before phase one. Without that callback, callers retain
responsibility for diameter/target consistency.

## Turnover and aging

The carbon12 branch of `MaintTurnoverSimpleRetranslocation` has zero carbon
retranslocation. Export all maintenance carbon as explicit litter: branch
loss removes sapwood, structural and storage mass; fine roots use root
lifetime; only evergreens lose the oldest leaf-age class by maintenance.
Reproduction has zero maintenance turnover. Understory lifetimes and the
source evergreen drought-lifetime factor are respected. The source annual
time conversion is 1/365 per daily call. Fractions that would produce negative
pools invalidate the proposal instead of being clipped.

`age_leaves` follows `PRTGenericMod:AgeLeaves`. It moves mass from a snapshot
of each young class into the next older one; it never cascades newly arrived
mass through multiple classes during one call. It exports no carbon. The
source gate checks the canopy lifetime even when understory lifetimes are
selected; that ordering is preserved. An enabled gate with zero selected
lifetime is invalid. Canopy-layer metadata must be a positive integer.

## Repair, storage and the daily journal

Phase one follows source sections III/IV. Evergreen repair demands use
priority times total leaf/root turnover. Deciduous plants maintain roots
only; hydraulically dormant deciduous plants repair neither. One common
funding factor uses storage plus net daily carbon and apportions leaf and
root demands simultaneously. All leaf repair enters the youngest class.
Partial replacement is allowed by the source and reported as `unmet`.

The storage stage then pays any deficit or stores a weighted share of the
surplus. A zero target is allowed on the deficit-payment branch, where
the source does not use it. Hydraulically dormant plants add positive daily carbon to their
storage target first, as in the source. A truly unaffordable deficit leaves
an invalid proposal; no carbon is borrowed or discarded. At a known
funding-cap exhaustion, remaining balance is represented as exactly minus
storage. This prevents a rounded source component sum from leaving a tiny
negative pool. Component fluxes remain the source values, and the ledger
exposes their ULP discrepancy. The selected funded-boundary tangent also
preserves the mass constraint.

`carbon_day_stage` uses this source ordering:

1. Compute maintenance/growth-respiration and raw NPP from a complete daily buffer.
2. Export maintenance turnover to explicit litter.
3. Age the remaining leaves.
4. Optionally correct diameter and recompute targets through `prepare_allocation`.
5. Repair priority leaf/root losses, then apply storage allocation.
6. With static `phase_two=True`, replenish leaf/root deficits, then live
   leaf/root/sapwood/storage deficits proportionally, then structural deficit.
7. Optionally apply the bound `growth_allocation` phase-three callback;
   otherwise return remaining carbon for that stage.

Phase two only increases pools below targets; above-target pools are retained.
Leaf additions enter the youngest class. Hydraulically dormant targets are
recomputed using the balance entering each phase, including the source
positive-balance addition to storage target. Negative incoming phase-two
balances invalidate the transaction. Exhausted funding is exactly zero;
rounding of component transfers remains visible in the carbon ledger.

The selected stage now accepts optional source grazing before turnover; see
[herbivory.md](herbivory.md). Optional prescribed phenological drop/flush
precedes the budget; see [phenology_fluxes.md](phenology_fluxes.md).
Use `stage.total_litter` for phenological plus maintenance export;
`stage.turnover.litter` remains maintenance-only. The per-individual journal is
`old pools + GPP = new pools + total litter + herbivory consumed + pending + maintenance + growth respiration`.
Herbivory's litter/atmosphere split is retained separately and must not be
added to maintenance-turnover replacement fluxes.
Optional `CohortPlantState.phenology` now persists status and elongation
through diameter correction/allocation. A source cohort callback supplies
leaf-on/off decisions and deficits; target/growth callbacks must consume
the updated factors/status. The example's callbacks do so. See
[cohort_phenology.md](cohort_phenology.md) for source gates and validation.
`valid` certifies this stage. `needs_further_allocation` is not permission to
drop its pending balance. Do not reset daily buffers or call the result a
complete daily FATES transition until all selected processes are committed.

## Reference and integration checks

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_vegetation_fixture.py
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_woody_fixture.py
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_growth_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/carbon_day.py --gradient
```

The checked Fortran fixture compiles unmodified source allometry primitives
and wrappers with a small PFT table and a supplied crown-reduction boundary.
The damage mapping stub supplies 0.25; this checks the fractional boundary,
not the unported damage-class mapping. Turnover/aging/repair statements are
extracted from the source with harness variables. Hashes, source revision
and compiler are recorded. There are 35 source cases: 15 allometry/cap cases,
four target combinations, four turnover configurations, four age transports
and eight phase-one allocations, including partial funding, dormancy,
unaffordable deficits, zero-target deficit payment and storage-exhaustion roundoff.

The woody fixture adds 37 compiled source cases: 21 wood/sapwood/damage/
elongation/cap configurations, eight phase-two allocations and eight ForceDBH
searches. Source wrappers and search routines are compiled unmodified, with
explicit PFT/derived-parameter boundaries and warning stubs. Cases include
overshoot retries, nonwoody elongation differences and zero-slope plateaus.
Forty-three new JAX checks compare masses, diagnostic slopes, areas and corrected
diameters; they separately verify actual mass AD, finite-difference search
gradients, masked batches, source ordering and conservative stage tangents.

The woody increment's focused run passed **113 tests in 16.38 s** across woody,
vegetation, carbon, optional interval-carbon and interval-controller modules.
The last full physics baseline remains 314 tests; it was not repeated for
these isolated biogeochemistry additions.

The preceding phase-two example derived initial sapwood/structure from source
allometry and advanced 48 physical forcing records, then applied turnover, aging, diameter correction
and phases one/two. Canopy geometry remains prescribed during the physical
day; there is no next-day structural feedback yet. Phase three is now
implemented in the growth module. Other phenological losses, litter/soil
routing and demography remain mandatory before this can become an executable vegetation spin-up.

That phase-two `carbon_day.py --gradient` run completed 48 intervals / 96 accepted
substeps. Results in kgC/m2 ground were GPP 0.005841195275862061, maintenance
0.00015509713005042435, growth respiration 0.001421524536452909, raw NPP
0.004264573609358727 and litter 0.0003619471425585275. Phase two used all
remaining carbon in this particular day (pending 0); that does not make
phase three optional in the model. The maximum daily carbon residual was
5.551115123125783e-16 kgC/individual. Water/energy residuals remained
2.1194157540094238e-13 mm / 6.209116286805107e-6 W/m2. The noon GPP trait
derivative was 4.762936278456196e-6 and passed central finite differences.

Maintenance differs from the earlier phase-one example because initial
sapwood/structure now come from the configured allometries rather than the
previous prescribed masses. This is a synthetic component integration check,
not historical calibration. Initial structure is already consistent, so this
example's diameter correction is zero; separate source cases and a coupled
stage test exercise positive corrections and corrected target recomputation.


The current example now starts fine-root/storage pools on allometry as well
and includes phase three. Its current outputs and remaining structural
feedback limits are recorded in [stature_growth.md](stature_growth.md).
