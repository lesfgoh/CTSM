# Source root profiles, PFT stress and lagged uptake

`biogeophys.root_profiles` implements the supported nonhydraulic path from
`FatesAllometryMod:set_root_fraction` and `EDBtranMod:btran_ed`. Current plant
physiology now receives PFT-specific stress, and soil extraction consumes the
source mixed uptake profile without applying stress twice. The coupled
example carries the required lagged conductance between accepted physical
advances and across midnight.

## Anatomical profiles

| Source mode | Distribution | Parameter units |
| --- | --- | --- |
| 1 | Jackson beta differences between interfaces | beta dimensionless; source converts depth from m to cm |
| 2 | Exponential evaluated at layer midpoints | a in 1/m; source deliberately applies no layer-thickness weight |
| 3 | Integrated half-sum of two exponentials | a,b in 1/m |

`source_root_profile` uses a common 1-D interface grid in metres, with leading
axes available for PFTs/members. It normalizes over the accessible prefix,
keeps the excluded suffix zero, and applies source roundoff correction to
the largest bin (first index at a tie). A maximum rooting index beyond the
soil count is capped as in the source wrapper. An empty/negative prefix is
invalid; no roots are inserted into an inaccessible layer. Modes are static
compilation choices. Group differing modes outside the kernel and stack the
resulting PFT table.

Supported parameter domains are 0<beta<1, a>=0 for mode 2, and a,b>=0 with
at least one positive rate for mode 3. The existing two-exponential helper
now supports the source's single-zero-rate limit. Invalid active profiles
return NaN values and valid=False so they cannot appear valid to downstream
consumers. Inactive PFT payloads can be NaN and return zero. The legacy
`soil_hydraulics.root_profile` keeps its earlier strict active-layer-count
contract; the source wrapper supplies the source maximum-index cap.

These are anatomical/biomass fractions. Root maintenance/fixation must use
these fractions, rather than the moisture-weighted uptake profile. The
source supports the supplied maximum rooting index; its host/permafrost
recipe remains an explicit caller input.

## PFT stress and mapping

`pft_root_stress` computes source activity for each PFT on a shared soil
column. Liquid volume must be positive and temperature must be strictly
greater than 271.15 K. Activity uses the effective/unfrozen porosity ratio,
negative matric suction in mm water, and PFT-specific opening/closing
suctions. Anatomical fractions weight that activity; their sum is the PFT
BTRAN, and source normalization produces the per-PFT uptake fractions.

`map_pft` gathers scalar/profile tables into cohort slots with explicit
zero-based IDs. Repeated IDs are supported; inactive slots can use -1 and
NaN payloads. Invalid active IDs invalidate the result. PFT padding and
cohort presence are different masks: a real unoccupied PFT still participates
in the source's initial fallback.

`aggregate_pft_roots` sums the **previous timestep's** cohort
`conductance_leaf_area` into PFT groups. That conductance already contains
leaf-area weighting; it must not be multiplied by density or crown area
again. Positive total conductance supplies PFT weights. Zero total uses
1/numpft over all real PFTs, including unoccupied ones. It then mixes the
normalized PFT uptake fractions and computes diagnostic patch BTRAN.

Source rootr renormalization is preserved: normalize only when its sum is
>1e-10 and its deviation from one is >1e-10. Tiny nonunit profiles outside
that rule remain source diagnostics and fail the physical distribution
validity check. All-zero uptake is retained with zero fractions; positive
unfunded demand is explicit in `consume_root_distribution.unmet_demand`.

## Soil/canopy coupling and memory

`prepare_pft_root_boundary` combines the current shared-column state, PFT
profiles/thresholds, cohort IDs and previous conductance. Its distribution
feeds the patch transpiration gate and root-water sensible enthalpy. Its
cohort stress vector feeds leaf physiology. The uptake distribution then
feeds `water_cycle_step` / `soil_column_step` through `root_distribution`.
`consume_root_distribution` multiplies it by the solved column transpiration
once; it does not repeat soil activity weighting.

`fractional_land_step(root_boundary=...)` accepts a ready boundary or a static
callback of the prepared soil state. The example uses the callback so tiny-
pond/phase preparation precedes PFT stress evaluation, matching the selected
land-driver ordering. Passing an independent root_distribution directly to
this coupled driver is rejected because canopy and soil must use the same
boundary. Legacy root-profile/threshold arguments can be None when the
explicit PFT boundary supplies them.

`EvolvingLandState.auxiliary` is optional, explicit, non-storage model memory.
Its fixed-shape PyTree is preserved by cover preparation and interval state
normalization. The example stores lagged cohort conductance there and updates
it from final physiology. The interval controller commits that memory only
on accepted advances, so rejected trials cannot change future PFT weights.
An invalid outer interval still returns only diagnostic prefix state; the
caller must reject it, including its memory. Auxiliary data are excluded from
water/enthalpy stores and must keep a stable cohort/PyTree layout.

The selected path has plant hydraulics and salinity disabled. It retains
source lagged uptake rather than replacing it with a same-step conductance
or transpiration-weighted mixture. Multiple cohorts can already map into one
PFT for roots; radiative/physiological aggregation is now available in the
coupled driver, including prescribed strata; see [canopy_aggregation.md](canopy_aggregation.md)
and [stratified_canopy.md](stratified_canopy.md).

## Source and regression checks

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_root_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --gradient
```

The generator compiles unmodified profile routines and extracted source PFT
stress/aggregation loops. Pointer/table access is replaced by explicit
harness variables. Source hashes, FATES revision, compiler and boundaries
are recorded. Eighteen cases cover the three profile modes/prefixes, uniform
and single-zero-rate limits, the source maximum-depth cap, frozen/empty
layers and the exact freezing boundary, differing PFT stress, repeated
cohort IDs, zero-conductance fallback and source mixture renormalization.

Local checks add masked/batched mapping, anatomical-parameter and suction
Jacobians, lagged-conductance derivatives, uptake consumed without a second
weight, heat/water conservation, and accepted-step memory/gradient behavior.
A root-profile beta parameter is differentiated through a real FATES land
interval and checked against finite differences.

The complete JAX CPU FP64 regression suite passes **528 tests in 910.69 s**.
This includes the 28 added root/mapping/coupled-memory checks and the existing
physics, carbon and vegetation regressions.

The two-day coupled example now uses different anatomical profiles and
opening/closing suctions for its two PFTs. It initializes conductance memory
to zero, exercising the source first-step fallback. It uses anatomical
profiles for root maintenance and processed fractions for extraction. Results:

| Quantity | Result |
| --- | --- |
| Daily GPP, kgC/m2 patch | approximately 0.00175835, 0.00175552 |
| Final diameters, cm | approximately 10.00816124, 15.00421648 |
| Final top-soil temperature, K | 295.2755927327449 |
| Whole-trajectory carbon residual, kgC/individual | 9.992007221626409e-16 |
| Maximum interval water residual, mm | 2.901845430614003e-13 |
| Maximum interval energy residual, W/m2 | 3.1341878962444348e-6 |
| Whole-trajectory water residual, mm | -6.750155989720952e-14 |
| Whole-trajectory mean energy residual, W/m2 | 1.1663240945415089e-7 |
| Final leaf-carbon Vcmax derivative, AD | 1.1366630051199829e-7 |
| Same derivative, finite difference | 1.1366772991600049e-7 |

The Vcmax check includes both days, environmental/carbon/geometry feedback
and lagged root-conductance memory. Relative difference is about 0.0013%.
These are warm, fixed-cohort/phenology, prescribed-neutral-stability checks;
no long-run spin-up or historical fidelity is established.

Shared-PFT radiation/profile aggregation and source-ordered multi-stratum
geometry are now implemented in the coupled driver. Next are
cold/phenology/topology transitions and
the remaining demographic/soil processes. See the current implementation
plan for full replay and validation requirements.
