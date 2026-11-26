# Accepted soil–methane records

`driver/soil_methane.py` connects the selected CENTURY/C12, non-FUN soil
stage to the two-zone methane checkpoint. Soil reactions consume oxygen
concentrations, demand and decomposition stress from the previous accepted
gas checkpoint. The current soil proposal supplies actual heterotrophic
respiration and potential nitrification to methane production and oxygen
demand. Independent caller diagnostics cannot override these coupled fields.

Pre-drainage reaction water and post-drainage leaching/gas water remain
separate inputs. Shared static geometry and oxygen parameters are checked.
The existing water-storage adapter preserves prior-record TWS feedback.
Soil pools, truncation journals, gases, annual history, oxygen diagnostics and
lagged water storage commit together. A combined carbon-fate journal includes
CH4 inventory, export, NEM and the source mixing receipt. It does not apply
NEM to atmospheric CO2; the selected offline/online exchange policy must be
implemented explicitly by the host.

`driver/biogeochemical_record.py` additionally selects the physical endpoint,
clock, carbon accumulation and daily ledgers with this soil/gas checkpoint.
It checks endpoint ground water, temperature, canopy, surface, snow and
aquifer stores against the supplied boundary fields. A failed proposal
restores the checkpoint and sets the sticky daily failure flag. Duplicate
clock records are rejected by the existing clocked-day contract.

The tests use controlled accepted physical packets. They validate atomic
selection, not a full physical solver trajectory. Six soil/gas checks cover
JIT execution, actual respiration coupling, lagged oxygen, rollback, carbon/
nitrogen/oxygen receipts and two-record AD against finite differences. Five
record checks cover commit, duplicate rejection and failures in each stage.

Validation on 2026-11-09: the new coupling/record tests plus existing clocked
day tests passed **17 tests in 30.24 seconds** on CPU FP64. A separate adjacent
regression selection (water storage, methane storage/hydrologic checkpoint,
methane checkpoint, soil biogeochemistry and soil reactions) passed **37 tests
in 35.53 seconds**. These are focused checks, not a current full-suite run.

## Next integration boundary

`driver/soil_gas_boundary.py` now derives physical reaction/gas inputs from a
completed source-groundwater proposal: pre-drainage temperature/liquid/ice
volume and MPa potential; post-drainage gas water, temperature, CH potential,
snow phases and surface water; and leaching water/fluxes. The organic grid
uses actual physical nodes/edges including its required deeper ghost node.
The full water profile is retained for leaching, even below the gas prefix.
Held plant, atmospheric and static BGC inputs remain explicit templates.
Surface runoff is assembled from actual surface routing receipts, excluding
perched drainage and numerical topology water discard. Source NLeaching reads
qflx_drain and qflx_surf separately; CH4's runoff lag also uses qflx_surf.
An optional [FATES root-respiration receipt](fates_gas_boundary.md) replaces the
gas template's root respiration from daily holds and gates the full record.
Resolved physical snow's leading active prefix is converted to native gas
bottom-allocated active slots without changing layer order; noncontiguous
physical masks are invalid. This mapping is covered by a nonzero-snow
regression and a real source-snow/non-aquifer accepted-record check.

`driver/physical_biogeochemical_record.py` maps those snapshots and complete
physical water stores into the existing atomic record selection. It currently
accepts one physical step or multiple steps with a valid deferred source receipt.
Unmarked multi-step records and duration mismatches fail without advancing soil/gas/clock buffers;
the last adaptive endpoint alone does not establish source hold order. Tests
use a real groundwater proposal with controlled clock/carbon packets, not a
complete host producer. Full adaptive scheduling and midnight updates remain
required. The source non-aquifer `SubsurfaceLateralFlow` branch has a distinct
bedrock-relative power-law flux and withdrawal/precision logic; the legacy
aquifer or selected perched kernel cannot substitute for that branch. Its
non-hillslope soil/crop water kernel is now ported and checked against twelve
compiled cases; [lateral_drainage.md](lateral_drainage.md) describes its signed
precision credit and energy receipts. Full non-aquifer host integration remains
open.
Validation on 2026-11-10: **four physical-boundary tests passed in 11.79
seconds**, including a temperature derivative through actual water physics,
soil and gas against finite differences; **five accepted-record tests passed
in 16.70 seconds**, including complete rollback and source-duration guards.
Fifteen adjacent soil/gas/record/storage tests also passed in the preceding
selection. A JIT-versus-eager bitwise comparison initially failed on roughly
2e-19 gas roundoff; the caller-overwrite test now compares the same JIT path
and retains exact equality. These results do not establish full source host
ordering or historical agreement.

`driver/water_storage_boundary.py` now maps actual physical column endpoints
to complete source storage inputs, preserving all thermal ground layers and
decoding resolved snow liquid/ice from enthalpy. Bulk and explicitly unresolved
snow are supported. Plant water, excess ice, aquifer baseline and hydrologic
activity must be supplied with complete column axes. A real water-cycle step
checks storage against its independent total-water ledger and checks rainfall
AD against finite differences. This removes manual endpoint-store duplication;
it does not manufacture missing vegetation/river inputs or a reaction snapshot.
The adapter, storage and water-cycle regression selection passed **19 CPU FP64
tests in 13.70 seconds** on 2026-11-09, including physical rainfall derivatives.

The adaptive physical producer must expose the actual pre-drainage reaction
snapshot and post-drainage water/fluxes once per source-length record. Its
adaptive attempts must not advance soil/gas histories. Do not reconstruct
pre-drainage water from an endpoint or sum repeated full-record reactions.
The selected groundwater driver now separates `groundwater_pre_drainage`
(recharge, table and aquifer charging) from `groundwater_drainage` (baseflow,
saturated storage withdrawal and surface excess). `GroundwaterStep.pre_drainage`
retains that real proposal through the water-cycle output. This follows the
WaterTable call in `HydrologyNoDrainageMod.F90` and the later Drainage call in
`HydrologyDrainageMod.F90`; the source ecosystem reaction call lies between.
The wrapper retains the original equations and independent water/heat checks.
Tests cover slope-independent pre-drainage stores, slope-dependent drainage,
failed recharge propagation and drainage derivatives. This groundwater-local
boundary is not yet the complete source host reaction snapshot: snow/surface
topology completion, non-aquifer perched/lateral paths and record-level
adaptive scheduling still need explicit staging before the host can use it.
The selected `water_cycle_step` groundwater path now completes its local
snow collapse/unresolved-snow equilibration before draining and exposes the
complete `WaterCycleOutput.pre_drainage` state. Groundwater excess is routed
separately through `drainage_surface`, with its runoff enthalpy and frozen mass
included by land, fractional-land and evolving-cover consumers. A real thin
snow-collapse case verifies that this snapshot includes the transferred soil
water and that its difference from the endpoint closes against drainage loss.
This supersedes the groundwater-local-only limitation for the local topology
path. The separate `source_snow_land` post-root topology wrapper and non-aquifer
paths still need staging; adaptive trials must not publish a record snapshot.
For the external source-snow path with source groundwater, the thermal root
now requests `defer_groundwater_drainage=True`. Its proposal contains recharge
but zero drainage; `finish_source_snow_land_step` applies source snow removal,
combination/division, soil transfer and receipts before
`finish_groundwater_land` drains that complete state. The latter adds baseflow,
optional perched export and surface-overflow heat to the physical journals,
retains the topology-complete reaction state and rejects double completion.
The thermal root is not rerun after drainage. This supersedes the external
topology ordering gap for the selected liquid surface-routing path. Explicit
groundwater plus post-topology pond freezing is currently rejected: its new
snow must be staged with optical memory, not silently omitted. Non-aquifer
and adaptive accepted-record boundaries remain required. Two new coupled
source-snow/groundwater tests passed in **36.64 seconds** on CPU FP64, including
independence of the reaction boundary from later slope/baseflow and AD versus
finite differences. Full original host thermal ordering remains unverified.
The added real thin-pack collapse test also passed (49.19 seconds), confirming
that the source soil transfer is present in the actual drainage input. The
existing groundwater-staging and source-snow regression selection passed
**nine tests in 178.53 seconds**, including optics/clock commit and unresolved
snow. These are focused CPU FP64 checks, not full cold-start replay.
Validation of this ordering change: **33 CPU FP64 regression tests passed in
130.76 seconds**, covering groundwater staging/drivers, water cycle, snow
collapse, fractional land and land energy/gradients. The subsequently added
combined collapse case passed with all four staging tests (10.19 seconds);
the final staging/groundwater-driver selection passed ten tests (25.72
seconds). These overlapping selections are not a full-suite result.
The staging, groundwater driver/reference, layered-snow groundwater and
physical storage-boundary selection passed **29 CPU FP64 tests in 29.96
seconds** on 2026-11-09. Independently compiled drainage matches physical
stores tightly; energy-receipt comparisons allow floating-point fusion
roundoff and retain the original absolute conservation gate.
Then wire this record transaction into the environmental day, including
midnight plant allocation, phenology and litter routing under one rollback.
Held FATES root respiration/annual NPP, full cold pools and parameter mapping
still need their actual producers. Historical replay remains unverified.
