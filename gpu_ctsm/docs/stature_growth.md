# Carbon-only stature growth and reproduction

`biogeochem.growth.allocate_phase_three` ports the selected Euler branch of
`PRTAllometricCarbonMod:DailyPRTAllometricCarbon`, including the source
`AllomCGrowthDeriv`, `TargetAllometryCheck` and
`FatesAllometryMod:CheckIntegratedAllometries` semantics. This completes the
three allocation phases for the supported fixed-topology carbon-only path.
It does not supply phenology, mortality, seed dispersal/recruitment,
patch/cohort operations. Organ-to-canopy feedback now has the baseline in
[vegetation_feedback.md](vegetation_feedback.md).

## Inputs and source decisions

`GrowthAllometry` groups the existing height/leaf/wood parameters and explicit
trim, crown-damage fraction, elongation factors, root:leaf multiplier and
storage cushion. `ReproductionParameters` supplies seed allocation, mature
allocation, diameter threshold and TRS logistic coefficients. Masses are
kgC/individual, diameter is cm, and the logistic slope is per mm. Leading
batch/site/patch/cohort axes must already be broadcast on prognostic state;
leaf carbon ends in the physical age-class axis. Mask inactive cohorts and
bind modes in static closures before compilation.

Leaf status uses source constants: off=1, on=2, shedding=3. Off/shedding
plants put their incoming balance into storage, even above allometry.
Hydraulic dormancy is supplied explicitly and must agree with off/shedding
status. Otherwise, positive carbon above 1e-9 kgC can fund stature growth.
Incoming nonnegative balances at or below that threshold remain explicit;
they are not silently removed or moved to another organ.

Before growth, every tissue must be at least at its target within 1e-9 kgC.
Above-target tissues are permitted and have their growth masks disabled.
Masks remain fixed throughout the solve. The source derivative always
includes structural growth even when its structural mask is false; that
behavior is preserved and covered by an above-target fixture. Target slopes
are the pinned source diagnostics, including the partial-elongation grass
sapwood inconsistency documented in [vegetation_allocation.md](vegetation_allocation.md).
Autodiff differentiates this implemented source algorithm.

Default reproductive allocation uses `seed_allocation` at/below the diameter
threshold and adds `mature_allocation` strictly above it. TRS models 2/3 use
the source logistic schedule for PFTs with max-height diameter greater than
15 cm; smaller PFTs use the default schedule. Exactly 15 cm is undefined in
the pinned TRS branch and is invalid here. A stable sigmoid evaluates the
finite logistic formula. Zero or negative total source allometric slope
sends the entire carbon increment to reproduction and leaves diameter fixed.
This produces reproductive carbon, not dispersed seed or new cohorts.

## Adaptive solve and transaction contract

The source's chosen solver is Euler (`ODESolve=2`). The first trial spans the
full incoming carbon balance. Each trial increments six total organ masses
and diameter, then compares enabled tissues with targets at the trial
diameter. The error tolerance is **1 kgC absolute per enabled tissue**, not a
relative tolerance. Failed accuracy checks halve the carbon step; accepted
steps retain that step size, clamped to remaining carbon. Rejected trials
never change accepted internal state. The source does not refine at the
reproductive diameter threshold.

A solve finishes after an accepted step leaves less than 1e-9 kgC, and must
finish within 300 attempts. Attempt 301 is failure in the source. A bounded,
rematerialized scan allows reverse-mode differentiation; `max_attempts` can
be reduced for explicit capacity tests, but cannot exceed 301. Gradients are
conditional on tissue masks, threshold branches and accepted step decisions.
They do not differentiate discrete acceptance or threshold-crossing times.

On completion, source flux normalization scales the organ increments to use
the original carbon balance. All new leaf carbon enters the youngest class;
older leaf classes stay unchanged. Diameter retains the integrated value.
The funded remaining balance is exactly zero, and component rounding stays
visible in `residual`. The journal is
`old organ carbon + incoming balance = new organ carbon + remaining`.

Outputs include per-cohort attempts, accepted/rejected counts, growth masks,
exhaustion, unnormalized integration remainder and flux adjustment. Invalid,
underfunded, nonfinite or exhausted growth transactions must not be committed.
The returned growth state remains the starting state on failed integration;
remaining carbon remains the original balance. Partial internal accepted
steps are diagnostic only. Batch validity is per cohort: the caller chooses
transaction boundaries and must honor every member's validity.

## Daily integration and validation

Bind `allocate_phase_three(state, parameters, reproduction, balance, ...)` in
a closure and supply it as `growth_allocation` to `carbon_day_stage` with
`phase_two=True`. Bind `prepare_allometric_allocation` as `prepare_allocation`
for source diameter correction and target recomputation. Daily ordering is:
budget, turnover, aging, diameter correction, phase-one repair/storage,
phase-two replenishment, phase-three growth/reproduction. The full journal
also includes maintenance/growth respiration, exported litter and any tiny
remaining balance. Buffers must remain owned by the caller until its complete
selected daily transition is committed.

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_growth_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/carbon_day.py --gradient
```

The generator compiles the extracted phase-three source block, unmodified
growth/target functions and Euler routine with the existing allometry
harness. Parameter access is replaced by explicit harness boundaries. An
unselected RKF45 stub fails if called; no RKF45 support is claimed. Source
hashes, revision, compiler and boundary assumptions are recorded.

Eighteen successful source cases cover ordinary/adaptive growth, above-target
tissues, partial grass elongation, TRS allocation, below/exact/above maturity
thresholds, grass mode, off/shedding storage, tiny balances, zero-slope
reproduction and the source's unconditional structural derivative. All five woody modes,
both root/storage modes, fractional crown damage and the small-PFT TRS
fallback have end-to-end source cases. A separate
compiled case confirms the 100 kgC increment hits the source attempt-limit
failure; the JAX path reproduces its rejection. Local checks additionally
cover masked NaN payloads/parameters, independent batch failure, capacity and
precondition rejection, organ/diameter/reproductive-parameter finite
differences, source-ordered daily growth and whole-plant conservation.

The physical-day example still prescribes canopy geometry. The separate
vegetation-feedback example now maps updated pools and diameter to canopy
area, LAI/SAI, height and photosynthesis for subsequent days under prescribed
environments. Coupling those quantities to land heat/water remains required. No
historical spin-up or complete ecosystem trajectory has been validated.


The updated 48-record example completed 96 physical substeps and one growth
step per cohort without growth retries. Diameter increments were about
0.03497532 and 0.00542270 cm; consistency corrections were zero. Daily
kgC/m2 totals were GPP 0.005841195275862061, maintenance
0.00040530305270620375, growth respiration 0.0013589730557889642, raw NPP
0.004076919167366893, litter 0.00037833126609751195 and pending carbon zero.
Maximum carbon residual was 2.706168622523819e-15 kgC/individual; water/energy
residuals remained 2.1194157540094238e-13 mm / 6.209116286805107e-6 W/m2.
The noon GPP Vcmax derivative remained 4.762936278456196e-6 and passed central
finite differences. Maintenance differs from the preceding example because
allometric storage/fine-root pools now replace the previously prescribed
masses, so respiration throttling also changes. No historical fit is implied.


Final focused validation passed **149 tests in 44.12 s**, including 36 growth
checks plus the existing woody, vegetation, carbon and interval regressions.
The earlier 314-test full physics baseline was not repeated for these
biogeochemistry additions. Existing vegetation and woody source fixtures
regenerated byte-for-byte identically after the harness refactor.
