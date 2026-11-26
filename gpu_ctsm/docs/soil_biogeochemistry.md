# Soil leaching, precision and checkpoint stage

`driver/soil_biogeochemistry.py:soil_biogeochemistry_step` assembles the selected
vertical CENTURY/C12/non-FUN/split-N/non-matrix soil processes. It runs source
reactions with concurrent organic transport, then post-drainage nitrate
leaching, then linked C/N precision control. This follows the leaching/precision
order in `CNVegetationFacade:EcosystemDynamicsPostDrainage`. Reaction physical
inputs and post-drainage water are distinct explicit boundaries. The full host
must supply them at the correct points in its accepted physical record.

`state/soil_biogeochemistry.py:SoilBiogeochemistryCheckpoint` retains both live
C/N pools and cumulative per-layer organic C/N truncation sinks. The driver
commits all fields together, or returns the original checkpoint. Its independent
area-weighted C/N receipts include respiration, litter/imports, supplementation,
gases/uptake, transport boundary and stencil exchanges, drainage/runoff exports,
truncation sinks and separate numerical mineral additions. Proposed intermediate
receipts must only be accumulated when the final stage commits.

## Nitrate leaching

`biogeochem/nitrogen_leaching.py` implements the pinned default
`use_nitrif_denitrif=True, use_nvmovement=False` path and native
`CNNStateUpdate3Mod:NStateUpdateLeaching`. The default for fast aqueous nitrate
movement is false in `bld/namelist_files/namelist_defaults_ctsm.xml`. Physical
water may include deeper layers beyond the decomposition grid: all physical
soil liquid contributes to the drainage denominator. Surface mixing uses the
source 5 cm interface-depth rule, including a partially intersected layer.
The default-real 0.05 literal is preserved as its binary32-promoted value.

Keep the source ordering: limit initial drainage by available nitrate, then
limit runoff against the remaining nitrate, then apply the soluble-fraction
cap to drainage. Changing this ordering changes strong-outflow results.
Negative water fluxes follow the source's nonnegative N-loss limiter; they do
not import N. Fresh nitrate imports are unavailable to earlier competition,
but are available for this later leaching calculation. The state update's
`max(new_no3,0)` has a separate numerical-import receipt.

The primitive can consume a precomputed movement-module leaching flux, but
does not produce the optional fast-movement state. The assembled driver selects
movement-off; fast aqueous redistribution remains unported. Entirely dry
columns or zero surface mixing water yield undefined source denominators and
are flagged invalid, not accepted using an invented dry-column formula.

Seventeen compiled complete-body/state-update cases cover ordinary/capped and
competing exports, zero/negative outflows, partial/exact-boundary surface
layers, locally dry layers, deep physical water, soluble-fraction endpoints,
tiny/negative-roundoff nitrate and the precomputed-movement-flux consumer. Additional tests check
independent export receipts, water/concentration AD and batching.

## Precision control

`biogeochem/soil_precision.py` ports the selected complete
`SoilBiogeochemPrecisionControl` body. The strict `abs(C)<1e-8` test acts directly
on pool concentrations, despite the source threshold comments' area units.
It truncates linked organic N with C even if the N is large. Serial pool sums
are added to cumulative source sinks, preserving signed tiny truncation.
Small positive mineral N is retained. Negative NH4/NO3 is set to zero only when
its magnitude is strictly less than `1e-8/1e4`; equality is not corrected.
The source does not add these mineral corrections to organic N truncation;
the port exposes their numerical import separately. Seven compiled cases
check strict thresholds, signed tiny C, linked N, existing sinks, positive
mineral retention and negative-mineral roundoff. Uncorrectable negative live
stocks are invalid proposals even when they match the source's raw output.

## Validation scope and remaining work

Nine assembled checks cover limited/supplemented N, new litter and mineral
imports, separate post-drainage water, persistent truncation sinks, repeated
soil steps, drainage-to-final-N gradients, batching and rollback of pools plus
sinks on upstream or final failures. Component validation includes the native
Fortran references; assembled tests independently close whole-column receipts.

This is a selected soil stage, not a complete host record or reconstructed
historical trajectory. The complete stage now defers mineral reaction candidates strictly greater
than -1e-12 to source leaching/precision; equality and larger negatives fail.
Standalone reaction–transport calls retain strict nonnegative mineral checks.
Flux validity remains separate from final-state positivity. A compiled litter-only
case exhausts tiny NH4 through actual competition and reaction arithmetic,
leaves a negative final-bit residue and verifies its explicit numerical-import
receipt and final nonnegative checkpoint. Methane/O2 evolution and selected
cold gas initialization now connect through [soil_methane.md](soil_methane.md).
Optional fast nitrate movement, full cold soil stocks/parameter mapping,
annual active-layer memory, deposition/fixation producers and outer physical/
vegetation/gas/clock transactions remain open. Full historical spinup/evaluation,
long-run gradients and runtime/memory measurement remain required.

The combined selected soil kernels/drivers and methane oxidation checks pass **200 CPU FP64 tests**
(43.11 seconds). This is focused validation, not a current full-suite result
or a historical-replay/performance benchmark.
