# Methane and oxygen port

The pinned soil defaults enable methane. Soil decomposition's lagged oxygen
stress and gas potentials' oxygen consumption/concentration are distinct
upstream fields. Completing their producer requires the gas state, CH4/CO2
production, oxidation, aerenchyma, ebullition, transport/competition, inundation
and annual history, plus source cold initialization and host ordering.
Explicit synthetic oxygen remains useful for component checks but cannot
replace this default model in historical reconstruction.

## Oxidation demand

`biogeochem/methane_oxidation.py:methane_oxidation_potential` ports the complete
calculation body of `ch4Mod:ch4_oxid`. It returns potential CH4 oxidation and
its stoichiometric O2 demand (twice the CH4 demand), in mol/m3 soil/s. This is
not a realized stock removal: `ch4_tran` must limit oxidation by available
oxygen together with other oxygen demands. The source oxidation body does
not assign its associated CO2 field, so the port does not invent that update.

The kernel preserves separate source choices: the saturated flag or a layer
below the water table selects kinetic parameters, while the one-based `jwt`
index alone selects Henry gas/water partitioning versus saturated water-volume
concentrations. Matric potential uses **mm**, unlike decomposition's MPa.
Unsaturated negative potentials inhibit oxidation exponentially; water volume
is bounded by porosity only where the source does so. Oxidation is zero at
and below freezing. Parameters are explicit inputs; diagnostic fixture values
are not a recovered historical parameter configuration.

`tools/generate_methane_oxidation_fixture.py` compiles the extracted complete
oxidation calculation body with original Henry/Rgas constants. Thirteen cases
cover saturated/unsaturated and mixed flags, water-table extremes, exact
freezing boundary, zero reactants, dry and oversaturated soil, moisture stress,
positive potential and zero maximum rates. Twenty-two checks compare native
CH4/O2 outputs, stoichiometry, temperature/concentration AD against finite
differences, frozen derivatives, batching, independent branch choices and
invalid inputs. These establish oxidation-demand parity, not full methane
state evolution or gas mass balance.

## Production and vertical redox memory

`biogeochem/methane_production.py:methane_production` ports the complete layer
calculation for the selected vertical-decomposition, non-lake FATES branch.
Actual soil HR supplies carbon, with its column SOM/litter totals and explicit
physical-layer profile. Source evaluation order retains the column rate,
depth partition and layer thickness rather than algebraically replacing the
calculation. FATES root respiration is a held, already vertically resolved
boundary in gC/m2/s per layer. Do not multiply it by root fractions or patch
areas again. Reconstruct its upstream daily producer separately; the source
itself uses held maintenance/growth accumulators as an approximation.

CH4 fraction uses the additional methanogen Q10, the source seasonal-inundation
factor when anoxia is off, rising-inundation redox suppression in the saturated
zone, and lagged layer saturation below the unsaturated-zone water table.
The final fraction is capped at 0.5 after these adjustments. Optional pH,
CN-limitation removal and microsite switches follow their source branches;
they do not silently change pinned defaults. First-year annual inundation is
represented by None, preserving the source missing-history branch.

Oxygen demand divides actual HR by a positive source o_scalar, adds root
respiration with 12.011 gC/mol, then adds POTENTIAL nitrification with 2/14
mol O2/gN. Competition-limited nitrification would give a different demand.
Past nlevdecomp, the source reuses the FIRST oxygen-scalar/fphr layer. The
kernel preserves this mapping and requires explicit physical-layer inputs.
Vertical-soil production has no new freezing gate: the source relies on
upstream water/respiration constraints. Lake/nonvertical alternatives are
outside this selected kernel.

Twenty-one compiled complete-layer-body cases cover redox/seasonal changes,
first-year/no inundation, water-table extremes, cold/zero HR, zero o_scalar,
nitrification controls, pH endpoints, optional microsites/fphr and the fraction
cap. Connected checks feed actual soil reaction HR and potential nitrification
through production, verify units/mapping and compare temperature gradients to
finite differences and the analytic combined soil/methanogen Q10 slope.

`update_vertical_redox_lag` ports the ch4 driver's memory update BEFORE
unsaturated production. It relaxes layer saturation toward one below the
current water table and zero above it, or adjusts instantly at zero timescale.
The timescale argument is seconds; the source reads parameter days and
multiplies by secspday. Four compiled sequences check repeated water-table
changes, finite/zero/fast/slow relaxation, including source cold memory of one.
The output is a proposal which the future gas/host transaction must commit
atomically. Gradients connect lag timescale through production; batched column
and parameter checks cover the pure array path. Production plus redox has
35 focused checks.

## Aerenchyma and ebullition

`biogeochem/methane_exchange.py` ports the complete `SiteOxAere` calculation,
non-lake `ch4_ebul` calculation and native patch-cap/column accumulation.
These return source/sink proposals; they do not advance gas concentrations.

Aerenchyma uses distinct effective transpiration roots (`rootr`) and diffusion
root fractions (`rootfr`). Transpiration includes the source Henry partition,
mm-to-m conversion and negative-loss limiter. Diffusion is restricted to warm,
vegetated layers below the water table; atmospheric gradients cannot drive
backward CH4/O2 exchange. Boundary-layer resistance retains the source 1e-12
conductance additions, even for zero root area or zero ground conductance.
Annual NPP may be negative (source floor zero); absent or nonpositive annual
above/belowground means select a 0.5 NPP ratio. Leaf area does not enter the
source formula: it uses a fixed factor of four instead.

The source mutates the local `poros_tiller` scalar inside its layer loop. In
unsaturated columns the ratio compounds ONLY at eligible layers, then applies
the minimum floor. A scan preserves this dependency and returns its history
and final value as receipts. This local scalar resets for each patch/call;
it is not a new persistent checkpoint field. The exact FATES woody-fraction
blend is exposed in `fates_tiller_porosity` without changing its coefficients.
Host vegetation/annual-NPP boundaries still need their actual source producers.

Each patch's aerenchyma-plus-transpiration loss is capped by
`concentration/dt + production` BEFORE patch-area weighting and serial column
accumulation. Capping a column mean instead would let one patch use methane
from another patch. The column requires an explicit complete set of patch
weights. Its total methane export already INCLUDES transpiration; the separate
transpiration output is a subset diagnostic, not a second export. O2 influx
is retained for later transport/competition.

Ebullition uses source atmospheric plus hydrostatic pressure, adding ponding
head only for saturated columns with positive pond fraction. It operates
below the water table and above freezing, with threshold `vgc_max * 0.57`.
The source rate is `(vgc-threshold)*concentration/dt`, not a substituted
excess-concentration formula. It can exceed concentration/dt under strong
supersaturation; preserve this proposal and let gas transport resolve the
actual stock/removal. Bubbles are released to the water-table surface later,
not directly removed from the column here. Lake alternatives remain outside
the selected soil configuration (pinned allowlakeprod is false).

`tools/generate_methane_exchange_fixture.py` compiles the native SiteOxAere
subroutine, complete non-lake ebullition body and patch-cap/serial column
block with original Henry, diffusivity and shared physical constants. Seventeen
patch, twelve ebullition and three column fixtures cover branch choices,
porosity compounding/floor, missing NPP means, frozen/bare/oversaturated
conditions, no-root/conductance limits, backward gradients, ponding/pressure,
strong supersaturation and patch caps. Forty-four checks cover those fixtures,
source-order distinctions, physical units, gradients and batching.

## Gas competition, bubble routing and virtual layer

`biogeochem/methane_competition.py` ports the native `ch4_tran` resource
competition before diffusion. It uses full land-timestep stocks plus local
production/imports, not oxygen that a later diffusion solve might supply.
When either CH4 or O2 is limiting, oxidation follows the more limiting
resource. The other resource's stress is recalculated against the reduced
oxidation demand; non-methanotroph sinks use the resulting separate stresses.
The source fixed-aerenchyma mode transfers a fraction of CH4 export to
oxidation without adding a corresponding local O2 sink. Preserve that optional
behavior and its explicit receipts; do not impose a new stoichiometric debit.

`route_methane_sources` serially sums limited ebullition and returns it to
`jwt`, the resolved soil layer immediately ABOVE the water table. At jwt=0,
unsaturated bubbles enter the virtual surface soil layer; saturated bubbles
become atmospheric export. Aerenchyma exports directly. Neither all bubble
production nor the transpiration subset should be booked as an extra export.
Independent area-weighted CH4/O2 receipts close across these transfers.

Seventeen compiled native competition/source/routing cases cover neither,
either and both resource limitations, recalculation with zero other demand,
zero stocks/demands, production/import supply, fixed rhizosphere oxidation
and all bubble destinations. Tests check native stress/realized flux/source
outputs, independent balances, cross-resource AD and batching. More CH4 can
redirect oxygen toward oxidation and reduce non-methanotroph consumption;
the gradient checks retain that coupled response.

`biogeochem/methane_surface.py` ports `surface_layer_oxid` and the virtual
layer's source ordering. Its water volume is field-capacity bounded, distinct
from resolved-layer oxidation. It evaluates potential oxidation on the OLD
layer, including incoming bubbles in that old volume, then changes thickness
and conservatively rescales both concentrations. New thickness is
`max(3*micro_sigma - pond_mm/1000, .05)` for unsaturated soil and
`max(pond_mm/1000, .01)` for saturated water. Competition then uses the resized
concentrations and the new bubble-input rate. Returned state is RESIZED ONLY,
not advanced by reactions or diffusion.

Fifteen compiled virtual-layer cases cover bubble input, growth/shrinkage,
minimum thickness, saturated water, freezing/dry/field-capacity conditions,
one-resource limitation and a native failure branch. In the virtual layer,
unlike resolved soil, the source does not recalculate the other stress when
both gases are initially limiting. Its leftover-resource check can therefore
reject the proposal. This behavior is preserved as valid=False rather than
silently repairing the source. Twenty-one virtual-layer checks include
old-before-new geometry order, separate resize/source journals, AD and
batching. A connected production -> oxidation/exchange -> competition ->
bubble routing -> virtual layer case closes both gas receipts; it does not
yet solve the diffusion equations.

## Phase partition and diffusion coefficients

`biogeochem/methane_diffusion.py` now implements the native Henry coefficients,
phase capacities and relative concentrations, soil/surface diffusivity, and
non-lake snow/legacy-pond surface resistance blocks. These are preparations
for diffusion, not a gas concentration update. Array order is atmosphere,
virtual layer, physical layers for Henry/relative concentration; capacities
and diffusivity omit the atmosphere. Species order is CH4, O2.

Above the water table, capacities include gas/liquid Henry partition. Below
it they use pore water volume. The virtual unsaturated layer uses top-layer
field-capacity water even at jwt=0; the saturated virtual water layer has unit
capacity unless storage freeze-out is enabled. Capacities reconstruct the
input total-volume stocks independently. Ground temperature sets the
atmospheric Henry coefficient, while top-soil temperature sets the virtual
layer's coefficient; these must not be silently conflated.

Freeze-out storage and cold diffusion are different controls. Optional
storage freeze-out floors liquid volume fraction at 0.05. Cold resolved
saturated diffusivity uses the unfloored liquid/ice ratio regardless of the
storage switch. The cold virtual saturated diffusivity instead uses its
selected storage liquid fraction. Unsaturated diffusion retains the original
peat/mineral blend and source organic-content cap, with pure peat selected
when organic_max <= 0. Diffusivity has the source 1e-12 floor. Closed-air-pore
values retain finite conditional AD; invalid negative-air domains are flagged.

Snow adds species-specific resistance in source layer order. Air fractions
above 0.05 use the gas expression; otherwise use water diffusion, then the
source floor. An explicit contiguous active-snow mask skips inactive slots
and their sentinels. Ground conductance is positively floored. The source's
legacy pond resistance applies ONLY with no snow and top-layer water greater
than porosity, with a separate frozen liquid-water correction. Explicit pond
water is already represented by the virtual layer: adding its resistance
again would double count it.

Twenty-two compiled complete native blocks cover water-table transitions,
saturated/unsaturated virtual layers, cold/storage modes, pure ice, dry/closed
pores, organic-content controls, zero/scaled diffusivity, airy/compact/pure-ice
snow, one active snow layer, frozen legacy pond and zero ground conductance.
Thirty focused checks compare capacities, relative concentrations, Henry
coefficients, diffusivities and resistances, reconstruct stocks, distinguish
storage/diffusion controls, check inactive snow slots/topology, and verify
soil/snow gradients and batching.

## Concentration solve and zone transaction

`biogeochem/methane_solver.py:gas_diffusion_step` now builds the native
species face conductances, atmospheric boundary row, Crank–Nicolson bands/RHS,
solves CH4/O2 and applies the source safeguards. Source phase-transition
Henry factors are retained on each side of the water table. The bottom is
zero-flux, including the source's special last-layer branch. The JAX dense
tridiagonal implementation remains differentiable; a specialized GPU solver
is a later profiling choice.

CH4 surface flux is computed BEFORE negative concentrations are raised to
zero. The added methane inventory is then subtracted from reported surface
flux. O2 has the source relative-concentration floor and total-volume ambient
cap; its signed numerical inventory change is journaled separately. An O2
boundary flux is an independent port diagnostic, not a claimed native source
history output. CH4 keeps the native strict abs(balance)<1e-8 gate and absorbs
only an accepted small discrepancy into surface flux. Larger discrepancies
are invalid proposals, not automatically corrected.

For saturated virtual water, the native matrix's atmospheric coupling uses
the virtual-layer Henry coefficient, while the old-state term and reported
flux use the ground-temperature Henry coefficient. They differ when those
temperatures differ. Preserve this source distinction, expose an independent
face-based scheme-exchange receipt, and retain native rejection when the
resulting C error is too large. The native small-balance flux adjustment
already absorbs an accepted C discrepancy; do not book it again as a second
numerical export. O2 retains explicit exchange and safeguard receipts.

The pinned driver sets dtime_ch4=dtime and performs ONE species solve per
zone. Its declared iter variable is unused. There is no active diffusion
substep loop to port; repeatedly applying full-step sources would change the
model. Adaptive physical solves must still feed the correct accepted host
record and gas call order.

`tools/generate_methane_solver_fixture.py` compiles native faces/bands/RHS,
the extracted original Tridiagonal routine, native safeguards and the methane
balance absorption using independently compiled phase/diffusivity inputs.
Twenty-nine cases cover all earlier phase/snow/resistance configurations,
explicit sources, both concentration safeguards, timestep/virtual-thickness
changes and a saturated Henry-mismatch rejection. Thirty-four solver checks
compare matrices, RHS, raw/final concentrations and fluxes, independently
close inventories, and differentiate temperature through phase/D/matrix/stock.

`driver/methane_zone.py:methane_zone_step` connects production, oxidation,
patch exchange, ebullition, competition, routing, virtual layer, phase and
diffusion into an atomic zone transition. It commits physical gas stocks,
virtual concentrations/thickness and unsaturated redox memory together, or
returns the original state. Whole-zone CH4/O2 receipts include physical
sources/exports and separate numerical effects. Inputs retain explicit held
FATES plant/annual boundaries and soil reaction diagnostics; geometry and
profile/column HR must agree. Six assembled checks cover saturated/unsaturated
updates, whole-zone receipts, failure rollback and repeated-step end-to-end AD.

## Inundation and two-zone transaction

`biogeochem/methane_inundation.py` ports runoff/snow/redox memory and the
native pre-biochemistry area remap. Runoff relaxation uses latitude<45,
not absolute latitude. Snow preserves the last snow-free fraction. Surface
redox lag updates after inundation diagnosis. Diagnosis itself remains an
explicit upstream stream/hydrology boundary; it must use the correctly
updated lagged runoff where its selected recipe requires that quantity.

The source mixes CH4 only when inundated area grows or shrinks. Virtual-layer
mixing includes the ratio of their unequal thicknesses. O2 is deliberately
unchanged, and its weighted inventory change is reported separately. First
step skips CH4 remapping and the native column conservation check; its possible
initialization inventory change is explicit rather than hidden in export.
Fourteen compiled native cases cover rising/falling/endpoint fractions,
first-step skip, snow retention, clamping, the northern latitude threshold,
southern high latitudes and instantaneous redox. Sixteen focused checks cover
these cases, inventory effects, gradients and batching.

`driver/methane_column.py` runs unsaturated then saturated zones and commits
both states plus inundation memory atomically. The first zone's modified
column conductance feeds the second, retaining the source snow-resistance
handoff. Shared vertical redox memory is carried across both. It reports
weighted CH4 export in mol/m2/s and kgC/m2/s, source -production+oxidation NEM
in gC/m2/s, independent gas journals and the native first-step-aware column
carbon check. NEM is a diagnostic here; the source offline/atmosphere policy
must control its eventual use in the host carbon flux.

Six assembled checks cover dry/mixed/wet endpoints, snow handoff, second-zone
failure rollback, first-step receipts and inundation-to-export gradients.
## Annual history, cold gas state and lagged oxygen checkpoint

`biogeochem/methane_history.py` ports the selected FATES-column
`ch4_annualupdate`. It increments elapsed seconds before deciding whether to
publish prior SOM-HR/inundation accumulators. Rollover resets accumulators,
skips the triggering sample and discards overshoot. Weighted inundation is
zero when accumulated SOM HR is zero. Preserve this source order rather than
substituting an inclusive annual average. FATES patch NPP statistics remain
its held boundary; the generic host patch annual loop is inactive for FATES.

Missing first-year means use an explicit initialized flag and zero payload,
replacing the source spval sentinel without losing its branch semantics.
The production kernel receives the flag dynamically, so an uninitialized
mean is different from an initialized zero mean without changing JAX tree
shape. Annual update runs AFTER new inundation and BEFORE both gas zones;
the updated annual mean is available to production on the rollover call.
Six compiled sequences cover ordinary/zero respiration, overshoot, preloaded
history, multiple rollovers and the real 365-day boundary.

`driver/methane_checkpoint.py` retains both zones/inundation, annual history
and the realized oxygen decomposition demand/stress for both zones. It selects
all fields together, or restores every old field. Unsaturated demand/stress
and concentrations supply the distinct lagged nitrogen-gas/decomposition
oxygen boundaries when the outer host connects them; do not conflate demand,
concentration and stress or update them during failed physical attempts.

`cold_methane_checkpoint(nlevsoi)` sets source soil/crop zero CH4/O2 physical
and virtual concentrations, surface thicknesses .05/.01 m, unit vertical
redox memory, zero inundation/runoff/annual accumulators, first-step true,
unknown annual means, zero O2 decomposition demands and unit oxygen stresses.
Twenty-four represented fields match compiled original InitCold assignments,
including their override order. This initializes active gas state only, not
physical soil, vegetation, soil C/N stocks, parameters or unused/deeper host
history fields. It does not reconstruct Dr Cheng's missing original restart.

Eleven added checks cover compiled history/cold fields, dynamic first-year
versus initialized-zero behavior, annual gradients, a cold gas step, lagged
oxygen outputs, annual rollover and atomic failure rollback. The checkpoint
remains a selected gas stage, not the whole physical/soil/vegetation/clock
record. Methane water-table-index and TWS-inundation producers now have
compiled checks and native ESMF stream mapping; see
[methane_hydrology.md](methane_hydrology.md). Full gridcell TWS and FATES annual
plant boundary producers, gridcell first-step synchronization, parameter/file mapping,
source NEE/offline policy and accepted host scheduling remain required.
Full historical replay and long-run gradients/performance remain unfinished.

The combined selected soil and methane production/redox/oxidation/exchange
regression passes **469 CPU FP64 tests** (95.16 seconds). Full gas evolution and historical replay remain
unverified.
