# Native canopy transfer and spread

`demography.canopy_transfer` ports the allocation and cohort splitting in
`EDCanopyStructureMod::PromoteOrDemote`. Fixed-capacity inventories retain the
native tallest-to-shortest linked-list order.

For nonnegative competition exponents, promotion weights crown area by
`height**exponent`; demotion divides by that factor. The source performs one
saturation pass and redistributes excess proportionally over remaining crown
area. Target area at least as large as the selected layer bypasses weighting
entirely. Targets below `nearzero=1e-30` return without transfer. These are
actual conditional branches, so unused overflowing height powers do not
contaminate otherwise valid gradients or no-op records.

For negative exponents, transfer is rank ordered: shortest first for demotion,
tallest first for promotion. Equal-height groups use 1e-3 m tolerance to the
first cohort of the group, not pairwise adjacency. Area is shared within the
group, then the algorithm advances until the residual is no more than the
source's 1e-9 m2 cohort tolerance. Source scratch-list sums are evaluated in
the original directional order.

Whole-cohort transfer uses the native strict area-difference tolerance.
Partial transfer copies every represented per-individual pool, phenology and
memory without scaling those values. The copy's count is the original count
times the clipped retained-area ratio; the original count is calculated by
subtraction. The copy stays in its original layer and is inserted immediately
above its original in the list; the original moves down/up one layer. Native
rounding can leave a zero-count original for the following level-1 termination
pass. That intermediate is preserved rather than prematurely discarded.

Overflow rejects the complete inventory. No truncated prefix is accepted.
Independent plant-carbon and individual-count journals gate the result, and
all host memory can veto the transaction. Additional host fields use
`extra_update(proposal,source_index,is_copy,crown_area,area_updated)` returning
`FusionExtra(memory,valid)`. This lets a host refresh native `c_area` for the
selected layer while retaining other copied values. An output-source index
and copy mask expose exact ancestry. Movement diagnostics use the moved
original's final count and the source sum of leaf, storage, fine-root,
sapwood and structural carbon, which excludes reproduction.

The fixture generator compiles the **complete original PromoteOrDemote
procedure**, with explicit held boundaries for per-individual forward crown
area, selected value-copy/PRT state and disabled hydraulics. Fifteen cases
cover weighting in both directions, saturation, trivial transfers,
non-transitive height groups, partial/whole tolerance boundaries, unselected
layers and rounded zero counts. Separate tests check capacity rejection,
complete copied memories, host-memory validation, native termination of zero
counts and conditional forward/reverse AD. Full allometry has independent
compiled-native fixtures; this reference does not compile the full original
cohort Copy or plant hydraulics implementation.

`demography.canopy_spread` implements the native site spread increment. It
sums absolute crown area of woody top-layer cohorts over all patches, divides
by total site area, then decreases spread by 0.05 above the closure threshold
or increases it otherwise, including exact equality. The result is bounded
within [0,1]. Areas are those calculated at **old** spread. A separate fixture
compiles the complete native spread routine with a held forward allometry
boundary and covers two patches, threshold equality and both bounds.

## Enclosing single-patch balance loop

`demography.canopy.organize_canopy` now implements this source sequence:

1. Terminate levels 1 and 2; store yesterday's canopy layer.
2. Determine current layer count (native empty-patch count is 1).
3. Demote each layer that exceeds patch area, with the layer-loop upper bound
   fixed before that phase. A newly created bottom layer is handled later.
4. Terminate level 1, then fuse cohorts.
5. Recalculate layer count, promote upward into deficits, terminate level 1
   and fuse again if there were at least two layers.
6. Recheck areas. Non-bottom layers must match patch area to 1e-7 m2; the
   bottom layer only needs to be no greater than patch area. Repeat as in the
   source, including its `nclmax+7` retry bound and error comparison.
7. Terminate level 3, store final layer count, and calculate rank-ordered zstar.

`CanopyLayerArea` recalculates cached crown area for **all** cohorts during
queries, beyond the selected-layer refresh in standalone `PromoteOrDemote`.
The implementation preserves that ownership on each query. Litter, counts,
canopy memory and movement diagnostics commit together.

`CanopyMemory` carries cached crown areas and yesterday's canopy layer through
all topology changes. Yesterday's layer is initialized after the two entry
termination passes, copied unchanged on splitting, and unconditionally
number-weighted on fusion, including for new cohorts. The wrapped host
callbacks continue to see their original extra-memory structure. Additional
area/transfer/fusion rules remain explicit; an optional begin callback can
initialize any duplicated host history fields.

The output includes native per-size-class demotion/promotion rates, movement
carbon, termination counts, final layer count and rank-ordered zstar. In the
non-rank branch, source zstar is retained. Native empty-patch layer count is 1.
Static cohort, layer, fusion-pass and balance-pass bounds reject the whole
result rather than accepting truncated work. The default balance bound is
`nclmax+8`: the original errors only after counter exceeds `nclmax+7` while
still unbalanced. An explicit lower resource bound can reject sooner.

The complete current inventory and litter are restored on any late failure.
When the caller supplies `initial_memory`, cached crown area and yesterday's
layer also roll back to that exact previous memory. Without it, the rejected
memory receipt has numeric zero payloads and cannot certify an established
checkpoint. Separate flags identify cohort/layer overflow and fusion/balance
exhaustion. Independent plant-plus-litter carbon accounting gates the final
commit.

The enclosing fixture compiles original complete `canopy_structure`,
`PromoteOrDemote`, `CanopyLayerArea` and `NumCanopyLayers`, with native patch
list methods and termination predicates. Held producer boundaries are forward
crown area `dbh*n`, selected value-copy/PRT masses, scalar total litter and
no-op fusion in separated-PFT/layer cases. Thirteen cases cover demotion,
promotion, rank ordering, empty middle-layer retries, third-layer litter,
pre-balancing removals, new-cohort exemptions, empty patches and native
counter failure. This is a coupled control-flow reference, not a compile of
the complete FATES allometry, fusion, litter and host drivers together.
Separate integration tests use actual nonlinear crown allometry/fusion,
source-weighted yesterday layers, reverse AD and whole-state rollback.

Patch dynamics and changing-population environmental feedback remain required,
along with cold initialization, historical replay and long-run acceptance.

Validation on 2026-11-18: the final canopy/cohort lifecycle selection passed
**140 tests in 54.92 s**, with zero failures/errors/skips
(`build/canopy_lifecycle.xml`). This includes 15 native transfer cases, the
six-case native spread loop fixture, conditional gradients, rollback and
existing insertion/termination/fusion/allometry regressions. It is component
validation, not a completed environmental trajectory or historical replay.

Enclosing-loop validation on 2026-11-18: **160 tests passed in 118.55 s**
(`build/canopy_organization_lifecycle.xml`, zero failures/errors/skips).
This selection includes the 13-case native canopy control reference, actual
nonlinear crown allometry/fusion, number-weighted yesterday layers, size-class
diagnostics, native tenth-attempt failure, explicit resource bounds,
whole-state/memory/litter rollback and a reverse derivative through the
combined loop. It also includes existing transfer/spread, recruitment,
termination, fusion and crown inverse checks. `/usr/bin/time -l` recorded
120.96 s process wall time, 2,713,894,912-byte maximum resident set and
2,880,982,448-byte peak footprint, with zero swaps. These are test-process
measurements, not historical replay throughput or long-run AD acceptance.
