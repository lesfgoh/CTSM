# Capacity-checked cohort insertion and termination

`demography.cohorts` introduces a fixed-capacity C12 cohort inventory. It carries
plant pools/phenology, individual counts, ages, heights, PFTs, canopy layers,
trimming, crown damage, source L2FR, active/new masks and cohort memories.
Respiration holds, daily accumulators, conductance, yearly leaf uptake and
signed allocation receipts move with their cohort. Additional host memories
must be supplied through the explicit `extra` PyTree with matching structure,
trailing shapes and dtypes. Empty allocation is not biological cold start.

## Recruitment and sorting

`insert_recruits` atomically selects the pre-withdrawal seed bank and entire
cohort inventory. Overflow rejects the full transaction, including seed debit.
It never publishes a truncated recruit prefix. Native new-cohort initialization
includes `isnew=True`, age zero, trim 0.8, undamaged class 1, zero conductance
and current accumulators, and the yearly uptake sentinel 999. Unknown native
respiration holds use zero payload plus `initialized=False`; they cannot be
read as mature-cohort zero respiration. The stored L2FR is the explicit PFT
trait assigned by native `Create`, distinct from patch recruit L2FR used to
construct initial biomass.

The ordering reproduces the actual `EDMain` sequence: repeated `InsertCohort`
in PFT order, then `SortCohorts`. New equals are inserted above existing equals
on an ordered list. Growth can temporarily cross old cohort heights, however,
so sorting concatenated old/new arrays directly is insufficient: it can reverse
native equal-height ancestry. The port first follows the original endpoint/
shortest-first interior insertion tests on a bounded index list, then performs
the stable followup sort. All memories follow this permutation.

Source recruitment precedes termination. Zero-count and signed depleted old
cohorts are therefore retained through this intermediate insertion boundary;
they must reach the subsequent native termination passes intact. A normal
physical inventory validator still requires positive counts and nonnegative
organ pools. No intermediate relaxation certifies a complete source record.

The seed debit preserves the native rounded-multiply-before-subtract boundary
using a JAX optimization barrier. In a larger compiled caller, fused subtraction
otherwise produced a small negative germinated residue when the separately
rounded native debit equaled the stock. This preserves source operation order;
it does not clip negative seed carbon or substitute a zero-residue shortcut.

## Termination

`demography.termination` ports all three native decision levels and precedence:
safemath count removal before fusion; non-new density/depletion removal after
fusion; and maximum-canopy-layer removal. Starvation diagnostic kind overrides
density kind when both apply, just as in the source. New cohorts are exempt
from level 2, not from levels 1 or 3.

`cohort_to_litter` follows `SendCohortToLitter`: whole terminated mass enters
fragmenting pools immediately, bypassing current outgoing fragmentation. It
does not repeat storage-to-seed conversion. Woody/nonwoody stem partition,
diameter-adjusted fuel fractions, leaf chemistry and root profiles are retained.
Signed depleted organ balances remain explicit; they can produce a signed
root/wood debit. The complete resulting litter stock must remain valid and
an independent plant/litter journal must close. An insufficient litter balance
or failed mapping restores all cohort and litter fields. Level 1 leaves
remaining depleted cohorts for fusion/level 2, rather than rejecting them early.

Survivor compaction preserves every cohort field/memory and returns the original
slot mapping. Removal-number/type receipts remain indexed by the input cohort
for source mortality accounting.

## Evidence and remaining integration

`generate_cohort_insertion_fixture.py` compiles original `InsertCohort` and
`SortCohorts` procedures plus selected original creation assignments. Six
cases cover ties, empty lists, inactive recruits, no recruits and crossed old
heights. `generate_termination_fixture.py` compiles original termination
conditions and direct litter-partition expressions with native fuel adjustment.
Fourteen cases cover threshold sides, new-cohort exemption, diagnostic
precedence, canopy limits, nonwoody routing and signed depleted balances.
Both artifacts retain source hashes/compiler provenance.

On 2026-11-18, **81 CPU FP64 lifecycle/adjacent tests passed in 27.00 seconds**
with zero failures/errors/skips. They include real allometric recruits through
insertion and finite-difference AD; complete memory permutation; overflow/
budget rollback; native insertion/sort/termination comparisons; immediate
litter/AD journals; inactive NaN payloads; and the insertion -> level-1 ->
level-2 boundary for zero-count/depleted old cohorts. Those composed cases have
no eligible same-status/PFT fusion pair; they do not implement fusion.

Mandatory next work is native crown-area/number-conserving fusion, patch
disturbance and canopy/patch organization, then full source environmental
checkpoint integration and changing-count physical feedback. Full cold
initialization, historical spin-up/replay and long-run AD/performance remain
required. These source lifecycle increments do not establish a demographic
trajectory or revive deferred snow-specific work.

## Fusion geometry boundary

`biogeophys.crown_inverse` now ports all five native crown inverse modes and
mode 4's full `size2dbh` trajectory: ten Newton proposals, up to 100 bracket
proposals, then 100 Illinois false-position proposals. A compiled-original
fixture covers 27 cases across all height modes, including native endrun
failures and genuine bracket/falsi recovery. A capped inverse exposes the
native unset request separately from numerical failure. Damage preserves the
original difference between power-mode division and mode-4 multiplication,
including mutation of the source in/out `c_area` value.

Physical root derivatives use the accepted equation `d*d*height(d)=size`.
Solver proposals are stopped for differentiation because rejected negative
bracket proposals can have undefined power/log derivatives. Both reverse and
forward AD cover area and height parameters; stopping proposals does not stop
accepted-root parameter sensitivity. Native iteration values and failure
behavior remain independently checked.

`demography.fusion_geometry.fuse_geometry` implements the default
crown-area/number conservation branch. It sums native forward crown areas,
inverts at the combined count, and preserves the source inverse area receipt.
When the capped inverse requests fallback, it selects number-weighted DBH,
applies `ForceDBH` against fused structural mass for woody PFTs, then
recomputes crown area. It keeps the current cohort's elongations. Component
checks cover all leaf modes, nonlinear area conservation, capped fallback,
structural correction and derivatives. These are component checks, not a
compiled reference for the complete `fuse_cohorts` procedure.

## Inventory fusion and atomic lifecycle

`demography.fusion.fuse_cohorts` now follows the original tallest-to-shortest
recipient traversal and full-list donor search. Donors can precede a recipient
in the list: after an earlier cohort's age changes, a later recipient can
absorb it. Do not replace this traversal with adjacent clustering or a single
upper-triangular pair pass. Neither height sorting nor compaction occurs
between fusion pairs or tolerance-relaxation passes. Native final sorting
preserves recipient ancestry for equal heights.

Eligibility preserves strict relative diameter, inclusive relative age,
same-PFT/damage/layer and equal `isnew` tests. Size tolerance multiplies by 1.1
when the count exceeds the configured maximum; age tolerance does so only
with age tracking. Source tolerance greater than 100 and explicit static
scan-bound exhaustion reject the entire inventory. Completed passes skip all
remaining pair traversals. The fixed bounds retain reverse AD support.

PARTEH pools and signed allocation use native `w*x+(1-w)*y`, where `w=n1/newn`.
Age uses the source's two separately divided weights. Cohort diagnostics use
`(n1*x+n2*y)/newn`. Mature respiration holds and daily carbon amounts are
weighted; new-cohort holds/buffers retain current initialization values.
Yearly uptake uses the native minimum if either value is the 999 sentinel,
and otherwise number weighting. Current phenology, conductance and C12 trait
L2FR remain current. The adapter's daily elapsed clock must match exactly
between fusing cohorts and is retained exactly.

Additional host fields require
`extra_fusion(current,donor,proposal,geometry) -> FusionExtra(memory,valid)`.
This explicit callback receives the source crown-area receipt, so a host
carrying `c_area` can retain the native inverse mutation. It also lets the
host update leaf biophysical rates and validate its additional diagnostic
memories. Their weighting is never inferred from array dtype or field name.
Any callback validation failure rolls back all represented fields. Independent
number and plant-carbon journals gate the complete fusion result. Depleted
signed pools remain legal here because level-2 termination follows.

The compiled fixture uses original fusion predicates, loops, pointer removal,
tolerance control, selected scalar memory assignments, uptake handling and
native InsertCohort/SortCohorts. Its geometry boundary is explicitly held to
uncapped crown area `d^2` and height `d`. Thirteen cases cover relaxation,
later-recipient ancestry, strict/inclusive boundaries, class separation,
sentinel handling, new defaults, empty/singleton lists and native failure.
Separate allometry fixtures and inventory tests exercise actual nonlinear
crown inversion and capped woody fallback. This does not claim a standalone
compile of the complete coupled EDCohortDynamics module.

`demography.lifecycle.cohort_lifecycle` connects native recruitment/sort,
level-1 termination, fusion/sort and level-2 termination with one late commit.
A mapping callback supplies roots and tissue traits for each exact inventory,
including post-insertion and post-fusion permutations. A late mapping or
termination failure restores the original inventory, pre-withdrawal seeds
and litter together. An independent whole-boundary carbon journal includes
plants, seeds and immediate litter additions. Composed tests cover fusion,
zero-count removal, signed depletion fate and late rollback after seed debit.

This boundary is one patch's C12 cohort lifecycle. Patch spawning/fusion/
termination, canopy organization and level-3 termination still follow outside
it. Full environmental checkpoint/feedback and source initialization/replay
are not certified by this component.

Validation on 2026-11-18: crown inverse, fusion geometry, insertion,
termination, recruitment and woody allometry passed **141 tests in 29.55 s**
(`build/fusion_components.xml`, zero failures/errors/skips). This selection
includes 43 crown-inverse checks and 12 fusion-geometry checks. It does not
replace the environmental trajectory or historical replay acceptance runs.

The broader lifecycle/seed/mortality/woody/checkpoint selection passed
**202 tests in 62.02 s** (`build/cohort_fusion_lifecycle.xml`). After adding
explicit host-memory validation and skipping completed fusion passes, the
final focused selection passed **25 tests in 24.86 s**
(`build/fusion_host_memory.xml`); both reports have zero failures/errors/skips.
