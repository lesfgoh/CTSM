# Source water storage and its methane timing

`biogeophys/water_storage.py` ports the selected soil/crop, nonurban/nonlake
`TotalWaterAndHeatMod:ComputeWaterMassNonLake` inventory and the `lnd2atm` TWS
conversion. The inventory includes column-area canopy liquid/snow, internal
plant water, unresolved snow, active resolved snow liquid/ice, surface water,
ALL thermal ground-layer liquid/ice/excess ice, and the active aquifer's
water minus its explicit reference baseline. Canopy values are already
patch-to-column averaged; do not weight them a second time.

Aquifer reference subtraction applies even though HydrologyDrainage calls
this routine with subtract_dynbal_baselines=False. That switch concerns
separate dynamic-landunit baselines, not the aquifer reference. Net water
storage may be signed, as the source allows. Existing raw conservation totals
in `driver/water_cycle.py:total_water` retain their original purpose and are
not changed to match this diagnostic.

The gridcell diagnostic is the complete effective c2g-weighted column mass
plus `river_volume_m3 / grid_area_km2 * 1e-3`, in kg/m2 (mm water). Complete
weights must be supplied; missing columns are not renormalized away. Other
landunit inventories need their corresponding source branches before general
grid use. Plant water, excess ice, aquifer reference and river volume are
explicit boundaries; disabled stores must be explicit zeroes rather than
inferred from missing inputs. Snow unresolved/resolved representations must
not count the same mass twice.

Nine compiled native cases cover all represented stores, aquifer reference
cancellation/signed/inactive behavior, resolved/unresolved snow, disabled plant
water, deep excess ice and river conversion. Eleven focused inventory checks
also cover full-grid weighting, derivatives, inactive sentinels and invalid
inputs. The generator retains source hashes, revision and compiler.

## Accepted-record ordering

The pinned driver calls HydrologyDrainage (producing endwb_col), then methane,
then lnd2atm (refreshing tws_grc from endwb_col and current river storage).
Methane therefore consumes the PREVIOUS accepted TWS diagnostic. Computing
current inventory early is permissible only if it is not used by that
record's methane diagnosis. Do not create an instantaneous TWS feedback.

`driver/methane_storage.py:methane_with_water_storage` retains gas plus lagged
TWS in a composite checkpoint. It diagnoses gas using the previous value,
prepares the new full inventory for the next record, checks selected-column
liquid/ice alignment with gas physical inputs, and commits both states together.
Invalid new storage rolls back gas and TWS even if the isolated gas proposal
succeeded. Physical state and outer soil/vegetation/clock still need the same
final transaction; this wrapper does not commit those external inputs.

`cold_water_coupled_methane_checkpoint` preserves the native InitHistory
TWS=spval until the first lnd2atm refresh; initialization's lnd2atm_minimal
does not populate TWS. The native cold assignment is compiled in the fixture.
For the reconstructed site's negative TWS slope this gives zero diagnosed
inundation on the first call. Do not substitute current inventory or a guessed
pre-spinup TWS for this source behavior. Restart input, if present, must use its
actual previous diagnostic instead.

Four connected checks cover delayed feedback, complete rollback, cold missing
TWS, and deep storage -> next TWS -> inundation -> gas-export AD versus finite
differences. Full physical accepted-record integration, complete land cold
stocks/parameters, FATES plant boundaries and long-run historical replay remain
unfinished. No original Dr Cheng restart was recovered or assumed.

The expanded selected soil/gas/storage regression passes **469 CPU FP64 tests**
(95.16 seconds); this is not a full-suite or historical-replay result.
