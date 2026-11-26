# Snow-free source-phase validation

The active replay target is tropical (user direction, 2026-11-17). Remaining
snow-specific work is deferred. A warm record can carry
`VegetationRecordRates(carbon, shortwave)` without a snow-optics producer;
carbon accumulation still requires independently balanced optical and thermal
shortwave receipts and the ordinary record/clock/coverage checks.

`tests/test_tropical_source_record.py` binds the actual example producers:

- implicit canopy/soil/pond physics and accepted adaptive substeps;
- one deferred non-aquifer source-duration drainage operation;
- first-step-inclusive source carbon windows and once-per-record temperature;
- actual site/cohort phenology, allocation and persistent fragmenting litter;
- old held litter into soil C/N, newly published respiration/NPP into methane;
- pre-drainage reactions, post-drainage leaching/gas and lagged oxygen/TWS;
- next canopy/ground optics and one atomic complete-state selection.

The fixture explicitly uses four physical/gas layers, three leading
decomposition layers, two established cohorts and one unit-area patch. Deep
root litter maps into the deepest represented decomposition layer and uses
that receiving layer's volume. Soil reaction parameters and initial C/N pools
are synthetic component fixtures; gas initializes from native cold gas fields.
Atmospheric and nitrogen/mineral boundaries are explicit held inputs. Ground
tracer conductance remains prescribed. Forcing is a repeated warm midday
record, not the historical meteorological archive. These choices establish a
connected numerical regression, not a validated site reconstruction or full
demographic trajectory.

This binding exposed a chemical/depth-axis error: the FATES litter export is
`(chemical class, decomposition layer)`, whereas soil reactions consume
`(decomposition layer, chemical class)`. The source assembler now transposes
explicitly, including square arrays. A non-symmetric regression covers square
and non-square capacities.

On 2026-11-17, the initial **three coupled tests passed in 124.88 seconds**
on local CPU FP64. They cover the cold partial gate, a following record,
late-gas-failure rollback, and 49 records through the next steady daily gate.
Every accepted record checks water/heat and combined C/N journals. The first
two-record version also passed independently in 212.44 seconds before JIT
call signatures were unified. Complete-state restart continuation and a
two-record trait-gradient check were subsequently added; their result must be
recorded separately when available.

Fresh validation after patch-root publication, actual plant-water receipts
and explicit initial scalar dtypes: **three forward/restart/49-record tests
passed in 96.27 seconds**, maximum resident size **3,507,994,624 bytes** and
reported peak footprint **3,503,427,712 bytes** (`/usr/bin/time -l`). The
shared-scan two-record **forward-mode trait directional derivative passed**
against centered finite differences in **372.19 seconds**, maximum resident
size **3,892,330,496 bytes**, reported peak footprint **9,206,162,528 bytes**.
These process totals include fixture initialization, compilation and execution;
they are not warmed per-record throughput or long-run memory bounds. Resource
logs report zero process swaps. Explicitly pinning initial scalar dtypes avoids
recompilation when continuing from a typed NumPy restart.

The expanded adjacent regression passed **97 tests in 92.15 seconds** on
CPU FP64. It includes held patch-root publication/rollback, source patch roots
overriding template data, accepted plant-water integrals overriding template
uptake, rejected water-integral imbalance, source scheduling, restart/scan/
monthly/replay transactions, C/N/methane and mortality rate components.

The first attempted fully unrolled two-record reverse-mode compilation was
stopped after heavy memory compression/swapping on the 16 GiB local machine.
Three forward/restart checks had completed before that compilation. This is
not a successful reverse-mode or memory benchmark. The revised directional-AD
test uses a shared two-record scan body and forward-mode JVP for its single
trait; broad reverse-mode spin-up remains a separate required measurement.

## Native patch roots and actual plant water

`biogeochem.fates_patch_boundary` ports native daily root-profile, fine-root
carbon and woody crown-area publication. Anatomical roots are an unweighted
sum over established cohorts, normalized over depth; fine-root carbon uses
individual counts/patch area; woody fraction uses total cohort crown area.
New cohorts and bare patches are skipped. The generator extracts the original
FATES expressions and records the source SHA256/compiler. Four compiled
cases and two weight/gradient/mask checks initially passed in 2.03 seconds.
The added held-boundary/soil-gas check still needs its fresh result recorded.
That check and the actual daily post-allocation root publication are included
in the fresh 97-test adjacent regression above.

An optional `EnvironmentalSiteState.patch_roots` checkpoint now publishes
these actual post-allocation fields with daily vegetation and holds them
between source gates. Failure restores them with every other store. Methane
uses their anatomical profile and woody fraction with an explicit native
`nongrass_porosity_ratio`; unrelated template profiles/porosity cannot replace
this authoritative publication.

Both record-rate containers now optionally retain actual accepted column
transpiration and layer root-extraction integrals. The selected single-patch
physical adapter uses the record mean transpiration and extraction/total
transpiration as methane's effective uptake profile. This differs from the
anatomical root profile and preserves the accepted adaptive water transport.
It checks their independent integral balance; zero transpiration gives zero
uptake rather than division by zero. Multi-patch transport needs explicit
patch integrals; this adapter rejects unsupported patch capacities.

## Long-run building blocks

`driver.trajectory.integrate_records` scans actual record callbacks, retains
compact caller-selected journals, rematerializes accepted work for AD, and
stops after a rejection. It preserves parameter dependencies across chunks;
it does not detach the spin-up checkpoint or claim constant-memory AD.

`io.checkpoint` stores every numerical leaf of a complete checkpoint in an
atomic NPZ file, without pickle. Restoring requires a trusted template with
matching tree, paths, shapes and dtypes, plus an identical explicit
configuration. Payload checksums catch changed arrays. Configuration must
identify source/parameter/member/forcing/calendar choices; the file does not
invent those inputs or authorize saving an unaccepted proposal.

`driver.monthly` accumulates accepted integrated amounts on explicit model
month bounds. Records crossing a bound are split by their record mean, with
exact overlap weights. Gaps, duplicates and rejected/nonfinite records cannot
advance it. Means are available only for fully covered months. The host must
select this ledger with the same final acceptance flag as the model state.

`driver.replay.advance_replay_record` supplies that outer selection. A model
proposal cannot publish its complete source checkpoint without the matching
monthly update; duration mismatch or monthly clock/coverage failure restores
both. Its pure callback interface composes with the rematerialized trajectory
scan and typed restart files. Two source/monthly assembly tests passed in
18.93 seconds; their source physics/BGC callbacks are controlled, so these
tests certify transaction wiring rather than a historical replay.

Seventeen checkpoint/trajectory/source-runner/carbon-receipt tests passed in
7.75 seconds; three monthly conservation/coverage/gradient tests passed in
1.08 seconds on CPU FP64. These are infrastructure tests. Full forcing-cycle
execution, historical monthly comparison, member-dependent spin-up and
measured long-run forward/AD memory remain required.
