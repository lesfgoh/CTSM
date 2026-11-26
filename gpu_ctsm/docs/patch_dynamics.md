# Native patch dynamics: transfer and fusion inputs

The single-patch canopy, patch-fusion and small-patch termination loops are
implemented. Native patch spawning and
full host history assembly remain before demographic environmental feedback
and replay.
The components below are inputs to that implementation, not a substitute
for those remaining operations.

## Complete litter and seed fusion

`demography.patch_litter.PatchLitter` represents one patch's C12 fragmenting
stocks, pending inputs, outgoing fragmentation receipts, viable/germinated
seed stocks, local/external seed inputs, seed decay and germination receipts.
It has explicit four-fuel, three-chemistry, soil-layer and PFT axes. Its seed
vectors are per patch (PFT only), unlike the patch/PFT bank in population state.

`fuse_patch_litter` follows original `FuseLitter`: recipient area divided by
combined area gives self weight, and donor weight is its complement. It
applies that arithmetic to **all** fields, including pending flux receipts.
Signed finite incoming receipts remain signed. Physical stocks must be
nonnegative. A stock-only carbon journal accounts for absolute mass in both
old patches; independent area-integral residuals also gate every receipt
component. Invalid areas, stocks or receipts restore the complete recipient.

A compiled fixture executes the complete original `FuseLitter` procedure,
with all 19 fields and 84 scalar values represented. Five area combinations
cover balanced and highly unequal weights. Checks also cover stock and area
derivatives, signed root inputs and whole-state rollback.

## Fixed-window history fusion

`biogeochem.running_summary.fuse_fixed_window` ports fixed-window `FuseRSumm`.
The native global cadence and clock index must agree. If donor index is zero,
source skips fusion entirely, even when completed-window means are populated.
With equal fixed-window indices, this also means a midnight pair keeps the
recipient's completed means and extrema. It must not be replaced by generic
area weighting of all summary fields at every clock phase.

The compiled reference executes the complete original routine in fixed-window
mode. It covers partial-window averaging, both index-zero inputs, source
clock-mismatch failures and endpoint weights. Additional tests preserve exact
recipient rollback and conditional derivatives. Moving-EMA fusion and full
patch history assembly remain separate requirements.

## Structural profiles and fusion predicates

`demography.patch_profile.patch_size_profile` ports original
`patch_pft_size_profile`. Despite the native `pft_agb_profile` name, its values
are **structural carbon only**, multiplied by absolute cohort number and
divided by patch area. It does not use an AGB fraction, leaf carbon or
sapwood. Source accumulates shortest to tallest. DBH lower bounds are strict,
upper bounds inclusive, with native lower edges 0, 5, 20, 50, 100 and 150 cm
and final upper bound 1e8 cm. Positive diameters above that bound remain
unbinned; the port exposes their number diagnostically without changing the
source profile.

`patch_fusion_decision` preserves the native forcing rules. Both ages must
be strictly greater than 200 years for forced-age fusion. Both total profiles
at or below 0.005 kgC/m2 force small-biomass fusion. Otherwise any occupied
PFT/bin with relative difference **greater** than tolerance keeps patches
apart; equality permits fusion. Identity, land-use and enabled nocomp class
boundaries still apply, and bareground label zero lies outside the normal
patch-fusion land-use loop.

The reference compiles the complete original profile procedure and the
original age/minimum-biomass/profile-difference block. It tests exact bin
boundaries, the giant-tree bound, age and biomass equality, 200% profile
difference and empty profiles. Class/identity filtering is covered separately.
This does not certify the enclosing patch-fusion traversal or its mutation.

## Two-patch transfer boundary

`demography.patch_fusion.PatchState` carries pointwise patch identity, area,
age, anthropogenic age, landuse/nocomp labels, stored layer count, zstar,
complete cohort inventory, canopy memory and full C12 litter/seed state.
Additional native patch fields belong to explicit `extra` memory.

`fuse_patch_pair` implements source scalar means, litter/seed/flux fusion and
native shortest-first donor cohort insertion. It preserves donor and recipient
absolute cohort numbers and complete per-individual memory. Cached cohort
crown area and yesterday's layer move with their cohort; they are not area
normalized. Equal-height donor ancestry matches original InsertCohort order.
Combined count overflow rejects the entire transfer. No accepted cohort is
truncated. Patch age and zstar use original donor-plus-recipient area products
and inverse combined area. Primary anthropogenic-age unset values remain in
that arithmetic, and stored NCL_p remains recipient's until canopy organization.

Additional patch fields require
`extra_fusion(recipient,donor,proposal,recipient_weight) -> FusionExtra`.
This includes native age-class mapping, running summaries, fuel/fire fields
and remaining diagnostic memory. The callback can reject the full operation;
its clocks must not be replaced with generic field weighting. The implemented
fixed-window helper and full litter receipt permit explicit source rules.
Moving-EMA/full host history assembly is still needed for a complete native
patch checkpoint.

The accepted donor becomes inactive with zero area. Its other numerical
payload is unspecified and must be masked by patch activity, including nested
cohort fields. Both original patches are restored on failure. Independent
journals check combined absolute cohort number, area, and plant plus litter/
seed carbon. The recipient structural profile is computed at combined area.

The native pair fixture compiles original scalar mean statements, the complete
shortest-first donor insertion block and original InsertCohort, with a held
validation method. Five layouts cover mixed/equal heights, either empty list
and both empty. Litter and history have separate complete-original-procedure
fixtures. Tests check source ancestry, all represented cohort memories,
absolute-count gradients, class/identity/capacity rejection, late history-clock
rollback, index-zero summaries and subsequent real cohort-fusion mechanics.
This is not a compile of every native patch field/producer together.

## Enclosing youngest-first fusion

`demography.patch_traversal.fuse_patches` now implements the native ordered
patch loop. PatchState leaves are stacked along a fixed youngest-to-oldest
patch axis. Active slots retain linked-list order; area-averaged ages do not
trigger sorting. Stable identity values provide native distinct-patch tests
and an exact donor/recipient merge trace.

The donor pointer changes inside the recipient loop: source saves donor's
older pointer, deletes donor, invokes cohort fusion and sorts the recipient,
then continues with that saved donor and the recipient's updated older link.
After the inner loop, donor advances once more. This differs from a simple
upper-triangular or adjacent-patch pair sweep. The implementation preserves
all those advances and compacts patch slots only after the complete operation.

Every merge resets profile tolerance to its configured initial value. A
land-use category still executes its initial pass when below its patch limit.
If its final count remains over limit, tolerance multiplies by 1.1; source
failure above 100 and explicit scan-bound exhaustion reject the entire site.
Land-use and enabled nocomp grouping, bareground exclusion and the source
multiple-bareground error are retained. All profile refreshes happen at the
original land-use/PFT/pass boundaries, including groups with no members.

`fuse_patch_cohorts` provides the actual native cohort-fusion consumer for a
point patch. It carries canopy cached area and number-weighted yesterday's
layer through the operation while passing original cohort host-memory trees
to explicit callbacks. Failure restores the entire point patch. The enclosing
patch controller requires a configured cohort_step producer; tests may hold
that boundary explicitly, but simulations must use the real producer.

Source recalculates the recipient's profile inside
`fuse_2_patches`, **before** cohort fusion; it does not immediately refresh
that cache after cohort fusion in the same pair loop. Preserve this ownership
rather than silently recomputing the profile at a different point. The
outer PFT/pass loops recalculate all profiles at their source boundaries.

Global area, absolute individual number, plant/litter/seed carbon and primary
land fraction have independent journals. Primary fraction uses separate
source-ordered sums of normalized patch area before and after fusion, keeping
its original rounding boundary. Any pair, history or cohort-consumer failure
rolls back all represented patches together. An optional previous profile
cache also rolls back exactly. Inactive patch numerical payloads may be NaN;
scalar conditional maps skip their physical calculations and preserve finite
reverse derivatives.

The reference compiles the complete original fuse_patches routine with
explicit held profile, area-mean/pointer-unlink pair and cohort-producer
boundaries. Thirteen cases cover merge traces, nonadjacent matches, tolerance
relaxation/reset, landuse and nocomp groups, forcing thresholds, categorical
failure, bareground checks, empty sites and pre-cohort profile-cache timing.
The last cache case uses the last land-use group; a later group's native
refresh would otherwise overwrite that cache. Separate tests exercise the
real crown/cohort consumer, canopy histories, site reverse AD and inactive
NaNs. Litter/history/pair primitives have their independent native references.

## Small-patch termination

`demography.patch_termination.terminate_patches` now implements the separate
native terminate_patches control flow. It uses the 0.01 m2 small-patch bound
and 0.0001 m2 forced bound, including equality. This routine uses pair patch
fusion without subsequently calling cohort fusion.

In competitive mode, the youngest patch is protected unless forced-small.
An eligible current patch first tries to absorb its older neighbor as donor,
then a same-label younger neighbor if needed. A forced-small patch that could
not merge remains at the same pointer. After the first retry, source can
adopt the neighbor's land-use and anthropogenic-age fields and merge. An
ordinary small patch above the forced threshold can advance without a merge
when neighbor labels do not match; it is not forcibly relabeled.

In nocomp mode, source searches youngest-first for the first other patch with
matching land-use and nocomp labels. A missing match emits the native warning
count. The current patch advances only after its resulting area is strictly
greater than the forced bound, otherwise the retry counter increments. This
also preserves repeated tiny merges that still leave an insufficient area.

When retry count exceeds ten, either the actual LUH driver's land-use
fraction or the source internal fraction must be strictly below the configured
minimum to permit rare-class removal. The internal vector sums oldest-first
`area/AREA` and does not renormalize away bareground. Source selects its
fallback target by starting at the youngest patch, then replacing it only
with a strictly larger non-bare candidate. An initially largest bareground
patch can therefore remain the target. The complete rare land-use class is
retagged to the target's categorical/anthropogenic fields and fused there,
its allowed-landuse flag is cleared, and traversal restarts at youngest.
Per-individual PFTs and absolute carbon are retained during
that label change. A self-target cannot represent a valid pair transfer:
the port explicitly rejects it instead of silently choosing a different
neighbor. That rejection has a separate test; it does not claim an accepted
native result for an aliased/deallocated pair call.

## Area precision and numbering

`demography.patch_area.check_patch_area` follows original area closure. An
absolute site-area discrepancy greater than 1e-6 m2 rejects the operation.
A remaining discrepancy above nearzero=1e-30 is added to the largest patch,
with ties choosing the first encountered oldest patch. Absolute cohort
numbers and per-individual pools are unchanged. Per-area litter and seed
concentrations also stay unchanged, so this creates a small signed carbon
resize increment. It is returned in kgC for addition to native
`patch_resize_err`, with the original rounded absolute seed/litter stocks,
multiply by area difference, then divide by original area. It is not an
unreported carbon source and must enter the enclosing numerical journal.

`patch_numbers` reproduces original set_patchno: oldest non-bare patch starts
at one, while nocomp label zero gets patch number zero, independently of the
mode switch. Stable PatchState identities remain separate from these mutable
native order numbers.

The termination boundary commits patch state, allowed flags, numerical resize
receipt and new patch numbers together. Resource exhaustion, history failure,
capacity overflow or source cycle/area failure restore all original patches.
A supplied previous patch-number array also rolls back exactly. Site carbon
journals account explicitly for the accepted resize increment. Inactive NaNs
are skipped and the complete accepted boundary supports reverse AD.

The compiled reference executes the complete original terminate_patches,
check_patch_area, set_patchno and get_current_landuse_statevector procedures.
Explicit held boundaries are pair area/stock means and pointer unlinking,
scalar PatchMassStock densities and the actual driver vector. Twenty-three
cases cover neighbor order, protection/forced/equality thresholds, retries,
ordinary unmatched labels, both adoption directions, nocomp warnings,
rare-class removal, bareground target selection, cycle/area failures,
oldest-largest ties and signed numerical resize. Separate tests exercise
resource rejection, a real late history-clock failure after a valid tiny
merge, inactive NaNs and whole-boundary reverse derivatives.

## Remaining patch dynamics

Patch spawning must use carried mortality rates with post-integration cohort
counts and precede fusion/termination/canopy in the original sequence. The
population proposal's pre-integration disturbance-number receipt is a demand
indicator, not the exact later spawning decrement. Full host/EMA memory assembly, initialization, demographic
environmental feedback and historical replay remain open.

## Treefall spawning foundations

`patch_treefall.py` implements native pre-growth woody upper-canopy area
generation, the joint daily disturbance/LUH cap, post-integration treefall
count proposals and complete non-burning `TransLitterNewPatch`. Twelve native
count/rate cases and three joint-cap cases preserve the annual rate cap before
frequency multiplication and the distinct daily death caps. The rare source
high-rate cap mismatch remains visible; its independent number journal rejects
the proposal instead of silently changing the source formulas. Understory
woody copies lose impact deaths; grasses split without impact, while top
grasses follow the top death branch despite not generating disturbed area.

Six compiled-original litter donation cases compare all 84 donor and receiver
values, including partial/full donation, grouped receiver areas, localization
and near-zero remainder. Existing stock and viable/germinated seed density
retain their native normalization. Only fragmentation and seed-decay receipts
copy by area; incoming/local/external/germination diagnostics stay unchanged.
Invalid geometry or stocks restore both complete states. Gradients are checked
away from branch boundaries. The later death/transfer/traversal increment is
described below.

Validation on 2026-11-19: **36 tests passed in 3.69 s**, with zero
failures/errors/skips (`build/treefall_primitives.xml`). The selection includes
native count/rate/cap and complete litter comparisons, existing patch-litter
regressions, conditional derivatives, inactive NaNs, malformed cohort-axis
rejection and rollback. These are component checks, not a multi-patch spawning
trajectory or historical replay acceptance.

## Treefall death, transfer and grouped spawning

`treefall_mortality_litter` implements the complete C12
`mortality_litter_fluxes` routing with plant hydraulics disabled. A compiled
original-procedure reference covers thirteen cases: top/understory woody and
grass cohorts, zero/partial/full storage-to-seed fractions, and full donation.
Dead storage released to reproduction enters viable seed stocks immediately;
the rest joins fine roots. Native per-area multiplication order and
shortest-first additions are retained. Site wood/fine-litter diagnostics are
absolute carbon increments. Impact mortality diagnostics preserve the native
legacy conversion and exclude reproductive carbon from total_c.

`donate_treefall_patch` composes literal counts, existing litter donation,
death routing and positive-survivor cohort insertion atomically. Native
spawning frees n<=0 copies before InsertCohort; canopy-zero copies therefore
consume no receiver capacity. Every surviving copy retains represented
per-individual state, with layer and yesterday layer set to one. Native cached
crown area is copied unchanged. Secondary-land anthropogenic age accumulates
AD/group-area weighted donor age, while primary unset age is retained.
Explicit host callbacks own cohort mortality diagnostics, CopyPatchMeansTimers
and unresolved disturbance/LUH rate rescaling. Capacity or late host failure
restores both complete patches. No generic host weighting is guessed.

`cleanup_spawn_patch` executes actual level-one termination, cohort fusion and
level-two termination, preserving canopy-cache ancestry through deletion and
fusion. It is applied after each donor and after all donors for the new patch.
Late producer failure restores the entire input patch.

`spawn_treefall` implements grouped treefall traversal. Area is summed from
youngest to oldest; donors process oldest to youngest. Grouped receiver area
is allocated once, rather than accumulated during donor transfer. New-patch
history is overwritten by each contributing donor, so the last contributing
(youngest) donor wins. Land-use/PFT pseudo-age insertion follows complete
original InsertPatch/GetPseudoPatchAge fixtures (eleven cases, including equal
ages and unsorted old ages), rather than re-sorting old patches. Noncompeting
PFT groups include label zero; competitive new patches use native unset
label -9999. Source area checks and numerical resize receipts run after each
group. Creation/transfer/cleanup callbacks must use actual mapped producers
in simulations. Independent whole-site count and carbon journals, complete
diagnostic ancestry, resource rejection and site-wide rollback are retained.

Validation on 2026-11-19: **72 tests passed in 133.06 s**, zero
failures/errors/skips (`build/treefall_lifecycle.xml`). This covers native
component references, actual grouped single/multiple-landuse and nocomp
spawning, actual cohort cleanup, late failure, diagnostic rollback and full
treefall-boundary reverse AD. `/usr/bin/time -l` recorded 135.49 s wall time,
3,356,229,632-byte maximum RSS, 3,585,954,016-byte peak footprint and zero swaps.
The complete original multi-mode spawn_patches routine is not yet a compiled
end-to-end reference. Fire, logging, land-use-change/remapping and final
multi-mode tracker clearing remain required; treefall-only execution must not
consume a state with pending other-mode demand. Full driver host assembly,
environmental feedback, cold initialization and tropical replay remain open.

Typed-history integration on 2026-11-19: an additional actual grouped-spawning
test passes in **20.57 s** (`build/treefall_complete_history.xml`). The new
patch copies the last contributing donor's complete fixed, EMA and optional
TRS histories, including differing initialized EMA clock indices. Both source
history copying and real cohort cleanup run inside the compiled boundary.
This extends the 72-test selection; it does not complete every host field or
multi-mode disturbance execution.

Validation on 2026-11-18: the final focused selection passed **38 tests in
4.49 s**, with zero failures/errors/skips (`build/patch_fusion_inputs.xml`).
It includes compiled-native values and failures, all 84 litter/seed values,
clock boundary behavior, profile thresholds, gradients and recipient rollback.
It is component evidence, not a completed multi-patch trajectory or replay.

Pair-transfer validation on 2026-11-18: **78 tests passed in 36.81 s**,
zero failures/errors/skips (`build/patch_pair_lifecycle.xml`). This selection
includes the new pair transfer plus existing profile, complete litter,
fixed-window history, insertion and cohort-fusion checks. It does not certify
patch spawning/traversal, full host checkpointing or historical replay.

Enclosing-traversal validation on 2026-11-18: **96 tests passed in 143.92 s**,
zero failures/errors/skips (`build/patch_traversal_lifecycle.xml`). The final
additional late-clock check passed in 15.37 s (`build/patch_late_clock.xml`):
it confirms a valid first merge, then verifies that a later actual
fixed-window mismatch restores original site cohorts, litter, seeds and
histories. `/usr/bin/time -l` recorded 146.91 s process wall time,
3,643,703,296-byte maximum resident set, 3,477,229,480-byte peak footprint and
zero swaps for the 96-test selection. These are test-process measurements,
not historical replay throughput or long-run acceptance.

Termination validation on 2026-11-18: **124 tests passed in 224.98 s** with
zero failures/errors/skips (`build/patch_termination_lifecycle.xml`). The two
additional native unmatched/adopt-younger branches passed in 21.14 s
(`build/patch_termination_extra_branches.xml`). The combined selection includes
native loops and area/numbering references, stock/history/pair primitives,
whole-boundary AD, inactive NaNs, resource rejection and late-clock rollback.
`/usr/bin/time -l` recorded 230.93 s process wall time, 3,391,373,312-byte
maximum resident set, 5,536,568,768-byte peak footprint and zero swaps for the
124-test process. These are component regression measurements, not completed
historical replay or long-run AD/performance acceptance.
