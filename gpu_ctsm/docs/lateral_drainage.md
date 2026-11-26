# Non-aquifer lateral drainage

`biogeophys/lateral_drainage.py` ports the non-hillslope, nonurban soil/crop
water equations in pinned `SoilHydrologyMod:SubsurfaceLateralFlow`. It is
distinct from the older aquifer `Drainage` path and from perched drainage.
It implements the bedrock-relative power-law rate, depth-weighted ice
impedance, sequential specific-yield withdrawal to bedrock, residual flux
limiting, upward bucket excess, top liquid/ice exports, watmin borrowing and
the bottom donor search. Effective porosity and parameters are explicit held
inputs. No hillslope inflow, stream routing or urban branch is inferred.

The source bottom search subtracts the remaining deficit when computing donor
availability. Unfunded restoration creates numerical water and a negative
qflx_rsub_sat credit in signed qflx_drain. The port exposes this import and
physical withdrawal separately, so it cannot be mistaken for real inflow.
One reference with zero effective porosity produces infinite table depth in
the original code during watmin restoration. The same diagnostic is retained
and the proposal is invalid. No finite table is substituted.

The native water routine holds temperature while redistributing water. The
port preserves that behavior and exposes donor export enthalpy, numerical
import enthalpy and the energy change due to redistribution at held
temperatures. These are accounting receipts, not a new heat solver. The host
must explicitly include this source energy term or choose and validate a
different thermal scheme before coupling; donor-enthalpy mixing cannot be
silently called source parity.

`tools/generate_lateral_drainage_fixture.py` extracts and compiles the original
water statements with gfortran. Host-object access is replaced by explicit
fixture variables; soil/crop and non-hillslope branches are selected, and
construct labels are renamed for repeated cases. The portable fixture records
the source hash and compiler. Twelve cases cover layer/table boundaries,
deep/shallow bedrock, high/zero drainage, dry restoration, oversaturation and
ice export, including the source-invalid zero-porosity case. JAX tests also
cover gradients, vmap, invalid inputs and a nonisothermal energy receipt.
On 2026-11-10, **29 CPU FP64 tests passed in 13.82 seconds** across lateral
drainage, perched drainage and groundwater staging. Sixteen cover the new
kernel, including all twelve compiled reference cases. This is focused
validation, not a full host or historical trajectory result.

Full host integration remains open: physical vertical-flow boundary selection,
topology/record scheduling, parameter mapping and atomic accepted-record
selection. This kernel does not enable the non-aquifer host mode by itself. Adaptive record staging,
midnight vegetation/litter, full initialization and replay remain required.

The next staging increment implements `groundwater.theta_water_table` and
`driver/non_aquifer_drainage.py`. Preparation follows the pinned
HydrologyNoDrainage order: PerchedWaterTable consumes the previous zwt, then
ThetaBasedWaterTable diagnoses the new zwt. The source default-real 0.9
threshold is preserved. Fully saturated columns use the lower interface of
the first layer. Nine newly compiled cases include threshold and bedrock
boundaries. This audit also corrected the older perched-table fixture/port,
which had incorrectly replaced the source threshold with explicit FP64 .9.

The prepared tables and effective porosity are held while topology completes.
The drainage stage then executes perched withdrawal followed by the lateral
kernel, preserving source temperature, adding liquid excess/enthalpy to the
surface store, exporting ice and exposing source/numerical energy terms.
Aquifer water remains unchanged; its existing depth slot carries the table
metadata. Shared bedrock/slope/yield parameters are checked. Independent
water/energy journals and valid flags apply to the whole proposal. This stage
uses actual WaterCycleState stores; the local physical producer described
below now consumes it. Full external-topology/adaptive host scheduling still
requires integration.
The local water-cycle host now accepts `non_aquifer_parameters` with explicit
perched parameters. It enforces an impermeable hydrologic bottom and bedrock
at that bottom, diagnoses before its local snow/soil topology, and drains
afterwards. There is no aquifer mass exchange. Both land-energy drivers add
the explicit source energy term and use donor export enthalpy; the evolving
interval ledger includes solid export. Excess liquid remains in h2osfc as in
the source instead of being silently converted to immediate runoff. Pointwise
execution can be vmapped; mixed bedrock prefixes require separate shapes.

The physical soil/gas adapter accepts this completed path. The accepted-record
adapter also requires wa to equal its explicit baseline, consistent with
WaterStateType cold initialization for use_aquifer_layer=false. This is baseline
cancellation, not removal of aquifer water from the diagnostic inventory.
Real water-step/land energy and lateral-parameter AD tests cover this wiring,
including a derivative through soil/gas and rollback on a bad baseline.
The external source-snow topology wrapper now defers this mode through its
separate topology stage, as described below. Full adaptive/midnight scheduling
and original host heat-order parity remain open.
On 2026-11-10, the three initial water/land checks passed in 7.31 seconds;
17 non-aquifer BGC/staging, accepted-record and interval tests passed in 30.45
seconds; and 16 adjacent water-cycle, groundwater-staging, physical-soil/gas
and storage tests passed in 28.93 seconds. The BGC checks include an AD/finite
difference comparison through physical lateral flow into soil/gas. These are
focused, overlapping selections, not a full-suite or historical replay claim.
The additional three-surface fractional-land energy check also passed (4.75
seconds), exercising the new donor/source heat accounting with snow and pond.

External source snow now requests `defer_non_aquifer_drainage=True` during the
thermal root. The proposal holds pre-topology diagnosis/effective porosity,
with no perched/lateral withdrawal. `finish_non_aquifer_land` then consumes
the actual topology-complete soil/snow/surface state, drains once, retains
the reaction snapshot and amends source/physical water and energy receipts.
Missing completion and double completion are rejected. Liquid excess remains
in surface storage and ice export remains separate. The source snow optical
memory is not rewritten by soil drainage.

The new nonzero-snow soil/gas integration test exposed and fixed a physical
adapter error: top-down physical active snow slots must be mapped to the
native gas solver's bottom-aligned allocated slots. The mapping preserves
layer identity and validates a contiguous physical prefix. A separate
regression checks masses, depths and active slots, rather than only total
resistance. Earlier no-snow boundary tests did not establish this mapping.
On 2026-11-10, **eight source-snow/non-aquifer and physical-boundary tests
passed in 55.43 seconds**, including snowy atomic soil/gas acceptance,
collapse transfers, held-snapshot independence, duplicate rejection and AD.
Thirteen adjacent local non-aquifer, BGC, groundwater-staging and source-snow
groundwater regressions passed in 87.71 seconds. Full adaptive scheduling,
midnight vegetation/litter and historical replay are still unverified.
The combined theta/lateral/staging, groundwater-reference and perched-drainage
selection passed **49 CPU FP64 tests in 11.45 seconds** on 2026-11-10. These
are component/stage checks, not evidence of completed historical replay.
