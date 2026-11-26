# Cohorts sharing a radiative PFT column

`biogeophys/canopy_aggregation.py` ports the non-`preserve_b4b`
`EDCanopyStructureMod:leaf_area_profile` accumulation and normalization.
Each cohort contributes its total/exposed leaf/stem profile and its crown
footprint to its (canopy stratum, PFT, leaf bin). Contributions use crown
footprint divided by total vegetated footprint, including in lower strata.
Leaf/stem profiles are then divided by that bin's accumulated crown area
only when area exceeds source `nearzero=1e-30`. The source outer gate on
total canopy area is also retained. The maximum participating cohort NV
sets each column's count, including snow-buried bins.

This preserves taper when a short-profile cohort ends above another cohort
of the same PFT. Averaging whole-cohort LAI and using a constant footprint
would lose that structure. The result retains total and exposed areas
separately and reports total LAI per stratum before bin normalization.
Leading batches, inactive NaN padding, PFT/stratum IDs and footprint bounds
are explicit; invalid active inputs fail validity. Zero crown area for an
active cohort is invalid. No competition or topology repair is inferred.

## Driver integration

`prepare_vegetation_radiation(..., cohort_pft=ids)` now accepts zero-based,
possibly repeated PFT IDs. Optical parameters remain per PFT; carbon pools,
allometry and physiology traits remain per cohort. Omitting IDs retains
the previous distinct-PFT-per-cohort convention. Radiation is solved once
per PFT column, then PAR, sunlit fraction, leaf area and total/exposed LAI
profiles are mapped back to cohorts. A cohort only uses its own NV prefix.

In particular, Norman `ScaleLeafLayerFluxToCohort` uses the **aggregated PFT
exposed LAI**, restricted to the cohort NV, with the cohort's own crown
footprint and density. Nitrogen attenuation similarly uses the PFT total
LAI profile. It does not revert to the cohort's original exposed profile.
Physical cohort profiles remain available for structural host properties.

The source physiology rate cache is retained for the carbon-only,
nonhydraulic, single-leaf-age branch. In that branch cohorts must be supplied
in source physiology traversal order, **tallest to shortest**. Each leaf bin
uses the first participating cohort's rates. Later cohorts can supply deeper
bins not yet computed. Multiple-leaf-age configurations recompute each
cohort's rates, matching the source branch. The selected driver still uses
Ryan respiration/C3 physiology; nutrient and plant-hydraulic branches remain
outside this boundary.

`prepare_vegetated_land` passes the same mapping into radiation and uses it
for per-PFT aerodynamic parameters. The coupled example accepts
`cohort_pft` in `integrate`, `advance_day` and `trajectory`, using it
consistently for radiative columns, root stress and anatomical-root respiration.
Root lag/accepted-step memory semantics are unchanged.

## Verification

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_canopy_aggregation_fixture.py
```

The generator compiles accumulation and normalization statements extracted
from the pinned Fortran source. It prescribes `VegAreaLayer` outputs;
geometry primitives have their own compiled fixtures. Five reference cases
cover repeated PFTs, different NV, two strata, empty PFT columns, partial/full
snow burial, below-nearzero area and zero cover. Source hash, revision,
compiler and harness boundary are recorded in the fixture.

JAX checks compare these profiles, area conservation and taper; exercise
batch/mask/index failures and layer-specific rate ownership; compare shared-
PFT radiation/physiology derivatives against finite differences; and exercise
shared mapping through the accepted land heat/water/carbon interval and its
Vcmax derivative. Existing distinct-PFT and root-memory cases are regressions.

The shared-PFT milestone passed **101 focused canopy/geometry/root/land tests in 263.88 s**;
the separate optical suite passed **15 tests in 10.61 s**, including the new
compiled buried-bin parity and failure-propagation checks. Sixteen tests were
added across these suites. The full repository suite was not repeated for
this increment; its preceding root milestone passed 528 tests.
The subsequent stratified-canopy increment includes these checks in the
full **552-test** regression run; see [stratified_canopy.md](stratified_canopy.md).

## Remaining boundaries

The evolving vegetation/land driver now accepts multiple physical strata,
with source-ordered geometry and above-canopy LAI feedback; see
[stratified_canopy.md](stratified_canopy.md). Canopy competition,
promotion/demotion, spread evolution and store transfer are still required.

Cold optical regimes also remain open. A diagnostic single-cohort case with
snow depth 3.5 m, a partially exposed upper bin and a fully buried lower bin
produces a converged Norman solve but negative leaf absorption (minimum
approximately -0.00324 per incident stream), failing physical-output bounds.
An additional compiled `PatchNormanRadiation` fixture with a transparent
lower bin reproduces negative leaf absorption in the unchanged Fortran
source. All JAX optical outputs match that fixture; a separate check confirms
that shortwave validity rejects it despite convergence and total closure.
That result fails the default strict physical-quality flag. An explicit
source-compatibility policy now retains the finite compiled-source output
with this flag false; see [cold_canopy_optics.md](cold_canopy_optics.md).
Resolving source-host transparent/buried-bin treatment is
required before cold vegetation replay, along with ground-snow optical state
and fully buried/bare transitions. The selected intercepted-snow boundary
and explicit clock are documented in [cold_canopy_optics.md](cold_canopy_optics.md).
No cold-start or historical spin-up validation is claimed here.
