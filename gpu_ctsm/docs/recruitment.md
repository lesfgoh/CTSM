# Default recruit construction and post-growth population proposals

`driver.source_demography` now composes actual daily allocation output with
source reproduction release, non-disturbance death, cross-PFT seed rain,
default seed stocks and immediate seed-decay soil export. It retains explicit
cohort counts, ages and patch/PFT seed pools in `PopulationState`. An independent
journal compares population-weighted plant carbon and seed stocks against
mortality litter, soil decay, external input and dispersal export. The dying
storage receipts from seed rain and mortality are cross-checked, preventing
double withdrawal from surviving plants. A failed seed stage restores both
population and post-growth plant inputs.

`prepare_source_mortality` captures pre-growth storage, diameter, count and age
using fully flushed allometric leaf targets, explicit actual host btran/root
profiles, soil temperatures and completed source tveg24. Current leaf biomass
does not replace the starvation denominator. The population proposal accepts
this immutable snapshot and checks its population/age coherence. Actual host
callback scheduling must call it before growth, not reconstruct it afterward.

This is the source **pre-disturbance** population boundary. Positive patch
disturbance demand is retained and `disturbance_resolved=False`; it is not
silently dropped or certified as a completed daily source record. Recruitment,
cohort insertion and patch/canopy operations still need to finish before the
whole environmental checkpoint can commit.

## Recruit construction

`demography.recruitment` provides default, non-prescribed C12 recruit
phenology, seed-limited count/debit and allometric candidate construction.
PFTs sharing static allometry modes are batched together. Patch recruit L2FR
and minimum heights are explicit. Native `init_recruit_trim=0.8`, undamaged
crown reduction zero and the source cold/drought elongation rules determine
leaf, fine-root, sapwood, storage and structural targets. Reproductive carbon
starts at zero and all leaves enter the youngest age bin.

The source upper count bound `1e20` and strict creation threshold `>1e-12`
are preserved. Sub-threshold germinated mass stays in its bank. Negative seed
residues are not clipped or silently accepted; persistent precision policy
still needs source audit for trajectories that encounter such roundoff.
Candidate construction does not insert, fuse, terminate or truncate cohorts.
The next topology producer must check fixed capacity before applying the seed
withdrawal and new cohorts together.

`diameter_from_height` ports all five native height inverses. Complete native
procedures generate fifteen value/diagnostic reference cases. Notably the
Martinez-Cano diagnostic derivative uses the original subtraction expression;
the mathematical derivative of the inverse value differs. The port preserves
that diagnostic while AD follows the actual value, as required by the plan's
separation of diagnostic slopes and mass derivatives.

The native recruitment fixture compiles source initial-phenology, C12 demand,
count and withdrawal expressions for eight cases, including the exact tiny
creation boundary and upper count bound. Actual allometric construction,
youngest-leaf placement, mass journals and trait gradients have additional
composed tests. This is not a compiled complete native `create_cohort` or
canopy-structure trajectory.

On 2026-11-18, **143 CPU FP64 tests passed in 51.58 seconds** across population
proposals, default recruits, height inverses, seeds, mortality, natural-death
fate, growth and woody allometry. Source population tests use actual daily
turnover/allocation output, with explicit mortality/seed inputs; they include
late rollback, positive disturbance retention and finite-difference checks.
The final explicit-capacity guards also passed a focused **33-test** run in
**12.93 seconds**, with zero failures, errors or skips.

Remaining mandatory work includes capacity-checked cohort insertion,
termination/fusion and canopy ordering, patch disturbance, full environmental
checkpoint/physical feedback with changing counts, cold-state reconstruction,
archive-driven spin-up/evaluation, and long-run AD/performance validation.
TRS, CNP and logging-harvest branches are separate configurations, not implied
by this default C12 implementation. Snow-specific work remains deferred.
