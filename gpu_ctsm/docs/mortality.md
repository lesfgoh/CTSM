# Selected mortality and natural-death proposals

`biogeochem.mortality` ports the normal-physiology, non-plant-hydraulic,
tree-damage-off rate branch of `EDMortalityFunctionsMod`. It includes
background, linear/exponential carbon starvation, non-hydraulic failure,
freezing stress and size/age senescence. The starvation denominator is the
fully flushed, damage/trim-adjusted allometric leaf target, supplied explicitly;
current leaf mass is not interchangeable. Source nearzero and disabled
senescence thresholds are retained. The 75%-root prefix and exact thaw gate
are separate source kernels; frozen-root protection does not require snow.

`demography.mortality.mortality_number_derivative` ports the source count
derivative. Canopy woody natural death splits into non-disturbance loss and
an explicit patch-disturbance demand. Nonwoody canopy plants are exempt from
treefall disturbance; understory receives all natural plus explicit logging
fractions converted using source years per daily call. This kernel does not
implement logging harvest exports or disturbance-area changes.

`prepare_natural_death` prepares the no-logging, post-turnover and
post-reproduction-release natural-death count/litter/seed proposal. Surviving
per-individual pools remain unchanged. Dying storage partitions between seed
rain and root fines using explicit `allom_frbstor_repro`; other dead tissues
use the existing source woody/nonwoody litter partition. An independent
population-weighted carbon journal closes count loss against litter and seed
receipts. Unreleased reproduction and excessive death reject the count
proposal; no carbon is silently discarded through count clipping. Positive
disturbance demand must still be consumed by a patch transaction.

`tools/generate_mortality_fixture.py` extracts the original rate, storage
ratio, root-index and count-derivative bodies, compiles them with gfortran,
and records source hashes/compiler. Twelve cases cover both starvation
models, excess/negative storage, zero allometric target, deciduous dormancy,
frozen-root and exact thaw thresholds, disabled senescence, size/age centers,
canopy/understory, woody exemption and understory logging.

On 2026-11-17, **18 CPU FP64 tests passed in 3.04 seconds**: twelve compiled
rate/root/count cases, three branch/gradient/batch checks, and three
natural-death population/carbon-fate checks. The latter journal/AD checks are
not a compiled complete-body mortality-litter or seed-bank validation.

The environmental source runner still uses fixed cohort populations. Complete
daily checkpoint publication with changing counts/topology remains required
before demographic replay. Seed, recruitment, cohort and treefall component
increments are recorded in [seeds.md](seeds.md), [recruitment.md](recruitment.md)
and [patch_dynamics.md](patch_dynamics.md); their existence does not establish
that environmental publication. Plant hydraulics, tree damage, prescribed
physiology and logging harvest are outside this selected rate configuration.

The selected reproduction/seed-rain/default-bank/direct-soil-export kernels
now have compiled native fixtures; see [seeds.md](seeds.md). Their complete
population checkpoint integration remains open. The native daily audit places
mortality calculation BEFORE current growth/turnover and count reduction AFTER
seed/litter integration; post-growth mortality would change the source model.

## Carried source mortality and patch disturbance snapshot

`demography/mortality_memory.py` represents native dmort separately from
component diagnostics. Mature fusion uses original count-weighted statements
for dmort, six natural components and four logging fields. Native dgmort has
no fusion assignment and retains the recipient value; recomputing total from
the resulting diagnostics would silently change the source. Current recruits
retain dmort/logging zeros and explicitly represented unknown component
sentinels through new-cohort fusion. The NaN representation of an otherwise
uninitialized diagnostic is an adapter convention, not a claimed numerical
value of uninitialized native memory. Top treefall copies receive the source
NaN diagnostic writes before n=0 copies are freed; surviving lower copies
retain all values. Five original-statement fusion cases and two Copy/treefall
cases are compiled in `mortality_memory_reference.json`.

`driver/source_disturbance.py` allocates typed SourceCohortMemory with an
explicit initialization mask and a separate host subtree. Mature consumers
reject uncomputed mortality; current recruits allow their native unknowns.
Fusion/copy adapters require explicit rules for remaining host fields. The
selected natural-rate initializer explicitly disables damage/logging.

`prepare_source_patch_disturbance` matches an actual pre-growth mortality
snapshot to the patch's counts, age, diameter and storage. It queries actual
per-individual crown geometry, refreshes native cached absolute area, stores
carried mortality and applies the shared .999 daily cap to supplied
disturbance/LUH rates. These changes commit together, or the complete patch
rolls back. Post-growth storage or integrated-count mismatches reject the
capture. Positive logging area demand rejects this logging-disabled producer;
zero cohort logging rates must not stand in for missing logging mortality.
The selected MortalityRates total now follows native cmort+hmort+bmort+
frmort+smort+asmort addition order.

Actual integration checks cover pre-growth rate/crown calculation, rate
capture before current carbon changes, treefall using post-integration counts,
carried mature fusion, recruit insertion/new fusion and conditional reverse
AD. The captured disturbance rate remains an explicit receipt for the later
spawning transaction. It must not be recalculated from grown/fused geometry.

Validation on 2026-11-19: **85 tests passed in 44.91 s**, with zero
failures/errors/skips (`build/source_disturbance.xml`). The adjacent selection
includes native rates/root/counts, natural death, seed banks, actual allocation
population proposals, native cohort insertion/fusion and the new carried
snapshot checks. `/usr/bin/time -l` recorded 45.79 s wall time,
1,223,000,064-byte maximum RSS, 839,780,224-byte peak footprint and zero swaps.
An additional exact restart check passes in **3.64 s**
(`build/source_disturbance_restart.xml`): both allocated unknown and captured
memories retain their complete typed tree, dtypes, arrays and clocks; restored
capture reproduces the accepted proposal. These are component/state tests,
not full dynamic environmental replay or long-run acceptance.
