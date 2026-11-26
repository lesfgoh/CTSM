# Evolving vegetation, crown geometry and physiology

`biogeophys.vegetation_geometry` maps current diameter and leaf-age carbon
pools into crown footprint, height/depth, LAI/SAI and source vertical layers.
`driver.vegetation_canopy` uses those fields for Norman radiation, nitrogen/
respiration profiles and nonhydraulic C3 leaf fluxes. The multi-day example
feeds carbon allocation back into these quantities on the next day. Leaf
and soil temperatures, humidity, boundary resistance and stress are prescribed
in this example. The subsequent coupled land energy/water baseline is
documented in [vegetated_land.md](vegetated_land.md).

## Source geometry and masks

Forward crown area follows `FatesAllometryMod:carea_allom`, `carea_2pwr` and
`carea_3pwr`. The spread coefficient interpolates the supplied min/max values;
the size exponent is leaf exponent plus the supplied difference. Leaf modes
1/3/5 cap diameter, mode 2 remains uncapped, and mode 4 uses capped diameter
squared times height. Crown damage reduces area fractionally. Inputs use
m2 crown/individual, so plant number cancels from the source wrapper. Inverse
crown allometry and the site spread evolution policy await demographic work.

`leaf_area_index` ports `tree_lai`: leaf carbon per crown area inverts the
exponential SLA profile until maximum SLA is reached, then uses a linear
maximum-SLA tail. SLA parameters enter in source m2/gC and convert internally
to m2/kgC. A `log1p` rearrangement avoids cancellation for tiny carbon. The
caller supplies cumulative LAI above the crown; the driver accumulates it
in source stratum order (zero at the top). The source positive-carbon gate and growth-parameter dependence
of nitrogen decay are retained.

`cohort_geometry` calculates SAI from fully flushed allometric leaf carbon,
independent of actual leaf elongation, with stem elongation and source SAI
scaler. When LAI+SAI exceeds configured VAI capacity, the source resets their
partition using that scaler and its `-nearzero` offsets. Negative resulting
areas are invalid; no negative area is sent to radiation. Crown depth follows
the source linear or height-capped power mode. Per-age leaf pools, trim and
shared height/leaf diameter caps are validated. Masked NaN payloads and
parameters return zero geometry and valid inactive slots.

`vegetation_layers` follows `GetNVegLayers` and `VegAreaLayer`, using explicit
VAI-bin widths. Strict `treeVAI > dlower_vai` determines the count, including
exact boundary behavior. Total and exposed leaf/stem profiles remain separate
so buried leaves still contribute to nitrogen attenuation. Physical bins use
the selected source constant-depth rule; snow clips their exposed depth.
Insufficient capacity invalidates the result instead of truncating foliage.
Counts, caps, snow boundaries and switches give branch-conditional gradients.

## Footprints, radiation and carbon units

The current driver accepts physical canopy strata, with optional
repeated cohort-to-PFT IDs and source tapered column aggregation; see
[canopy_aggregation.md](canopy_aggregation.md) and
[stratified_canopy.md](stratified_canopy.md). Canopy-layer
competition, promotion/demotion and evolving site spread are
not performed here. Active top-stratum footprints must fit within patch area;
overfull proposals are invalid and need those structural operations.

Two area quantities are deliberately retained:

- `crown_fraction = crown_area_per_individual * individuals_per_m2_patch`.
- Norman weights divide those footprints by their top-stratum sum, following
  the vegetated-area normalization used by `leaf_area_profile`.

Leaf PAR and shortwave radiation are evaluated per vegetated area. Cohort
carbon flux scaling uses actual footprints and actual plant density, as in
`ScaleLeafLayerFluxToCohort`. The normalization does not change a cohort's
physical crown area or multiply its per-individual carbon flux twice.
`canopy.patch` carbon diagnostics use actual patch-ground area. An active
zero-VAI cohort alongside scattering cohorts still requires an explicit
transparent-column/host bare-area policy; the current source-normalized
radiation validity checks expose that boundary.

`radiation.shortwave.mix_patch_shortwave` mixes the vegetated response with
an explicit bare-ground shortwave response. It returns W/m2 **patch ground**;
leaf PAR retains its per-leaf-area convention. The mixer propagates Norman's
residual weighted by vegetated fraction. It neither removes that residual
nor alters the source's albedo correction threshold. Endpoint, budget and
cover-gradient checks verify the mixture. A subsequent `CanopyMosaic` land
boundary now mixes longwave, turbulent heat, evaporation/transpiration and
surface stores; see the coupled boundary document.

## Validation and multi-day feedback

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_geometry_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetation_feedback.py --gradient
```

The source fixture compiles forward crown wrappers/primitives, `tree_lai`,
`tree_sai`, `tree_lai_sai`, `CrownDepth`, `GetNVegLayers`, `VegAreaLayer` and
`DecayCoeffVcmax` from the pinned Fortran source. The harness supplies a PFT
table, three VAI bins and fractional damage-class boundary; inverse crown
calls fail explicitly. Hashes, revision, compiler and assumptions are recorded.
Twenty-two cases cover all five crown/leaf modes, above-cap diameter, crown
damage, understory attenuation, maximum-SLA/VAI caps, leafless stems, partial
snow burial and both crown-depth modes. These are geometry-routine parity
checks; the complete pointer-based host canopy algorithm is not compiled.

Local checks additionally cover geometry/leaf-mass gradients, exact prefix
boundaries, capacity failures, masked parameters, per-age pool validation,
actual versus normalized footprints, leaf flux scaling, night physiology,
independent patch batching, shortwave mixing and a two-day carbon journal.

The two-day example uses 48 half-hour intervals per day, source respiration,
turnover, aging, diameter correction and all three allocation phases. It
recomputes geometry/radiation/physiology from the current organ pools. A
frozen-geometry comparison changes only that feedback path. Results:

| Quantity | Result |
| --- | --- |
| Daily GPP, kgC/m2 patch | approximately 0.00153935, 0.00153960 |
| Final diameter, cm | approximately 10.00683148, 15.00334320 |
| Final in-crown LAI | approximately 1.14770810, 1.09867826 |
| Final vegetated footprint fraction | 0.3767073849770121 |
| Last-day GPP minus frozen geometry, kgC/m2 | 2.5109779644837124e-7 |
| Maximum whole-trajectory carbon residual, kgC/individual | 1.0345890810725678e-14 |
| Final leaf-carbon Vcmax derivative, AD | 1.0217767248335396e-7 |
| Same derivative, central finite difference | 1.0217767274639522e-7 |

The derivative includes the two-day allocation/geometry feedback with fixed
initial biomass and prescribed environments. No spin-up or environmental
state derivative is implied. The original `carbon_day.py` remains a separate
physical-day example with prescribed canopy geometry.

## Connection to land

The next connection described by this increment now exists in
[vegetated_land.md](vegetated_land.md): cached radiation feeds trial physiology
in the thermal root, height affects roughness/transfer, and a bare/vegetated
mosaic closes shared soil/snow/pond water/heat ledgers across two physical
days and midnight carbon allocation. The prescribed-environment example
here remains a smaller geometry/physiology regression. General root/PFT
mapping, canopy competition/spread and the remaining demographic/soil
processes still precede a full cold-start replay.


Final validation passed **201 focused tests in 72.62 s**: 39 new geometry/
feedback/mosaic checks, the 149 prior carbon/vegetation/interval checks, and
13 existing radiation regressions. The two-day example and its through-
trajectory trait finite difference also passed after shortwave mixing was
connected. The earlier 314-test full physics baseline was not repeated for
these additions; no coupled multi-day land heat/water claim follows from
this prescribed-environment check.


Subsequent full verification, including the coupled land/mosaic addition,
passed 500 tests. See [vegetated_land.md](vegetated_land.md) for the current
closed heat/water trajectory and through-trajectory gradient evidence.
