# Multi-stratum vegetation geometry and exchange

`prepare_vegetation_radiation`, `vegetation_canopy` and
`prepare_vegetated_land` accept `cohort_stratum` (zero-based cohort IDs) and
`strata` (static number of physical strata). Defaults retain the single-
stratum path. Use `vmap` for independent patches; topology is prescribed.
PFT IDs and stratum IDs are independent, so a PFT can occupy several strata.
The Norman solver uses physical strata rather than padding that axis: pass
the actual stratum count, with supported occupied columns in each stratum.

## Source geometry ordering

`EDCanopyStructureMod:UpdatePatchLAI` processes complete strata from top to
bottom. A lower cohort can be taller than a cohort assigned to a higher
stratum; sorting by height alone cannot implement this ordering.

The port first computes top-stratum geometry and its total footprint. It
then computes each lower stratum with cumulative **total** LAI above it,
including snow-buried foliage. Each completed stratum contributes
`sum(treeLAI * cohort_footprint / vegetated_footprint)` to that cumulative
LAI. This feeds the source SLA inversion and fully flushed SAI calculation.
The same total-stratum LAI is used above each PFT profile in physiology's
nitrogen/respiration attenuation. Geometry and light transport both transmit
upper-leaf-carbon derivatives to understory photosynthesis.

Vegetated cover is the **top-stratum** crown sum. Lower crown footprints do
not add to that cover. Aggregation uses the same denominator across strata,
preserving source per-bin taper and lower-stratum gaps. Overfull strata and
bad IDs fail validity; no competition/spread correction is inferred.

Single-leaf-age source rate ownership now keys on **(stratum, PFT, leaf)**,
preventing rates in one stratum from being reused in another. Cohort array
order must still match the source tallest-to-shortest physiology traversal
for this branch. Multiple leaf ages recompute cohort rates as before.

## Host exchange weighting

`update_hlm_dynamics` supplies distinct host weights:

- Roughness and displacement use top-stratum crown footprints only.
- Characteristic leaf width uses total LAI+SAI times footprint over all strata.
- Exposed LAI/SAI include all strata, per vegetated footprint.
- Canopy height is the tallest active cohort, including a tall understory.

The port keeps these weights separate. Canopy emissivity retains the host
attenuation `1-exp(-(ELAI+ESAI))`; the existing mosaic converts local canopy
fluxes to column budgets. All strata share the selected host canopy
temperature/humidity root. This does not introduce independent temperatures
per stratum or alter the selected host turbulence formulation.

## Validation and example

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_geometry_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/vegetated_land.py --two-strata
```

The geometry fixture now adds four compiled `tree_lai_sai`/`VegAreaLayer`
results: two consecutive strata at two upper-carbon values. The harness
passes the source top-stratum LAI into the lower crown; existing 22 geometry
reference cases remain separate. JAX checks compare all geometry/profile
outputs and the LAI passed from above. They also check upper-carbon
derivatives of understory geometry/photosynthesis, rate ownership across
strata, tall-understory host weights, invalid/overfull strata and padding.
Coupled checks exercise accepted water/heat/carbon integration and compare
its understory GPP derivative with respect to upper leaf carbon against
finite differences.

The full JAX CPU FP64 regression suite passes **552 tests in 1484.06 s**,
including eight tests added for this increment and the preceding shared-PFT
checks. The focused geometry/stratum run passed 40 tests in 27.01 s. Full-suite
wall time includes compilation and overlaps independent example validation;
it is not a trajectory throughput benchmark.

An additional manual compiled-source comparison used three strata (the
pinned FATES `nclmax`), with the geometry-test parameters, diameters
10/15/20 cm, leaf carbon 0.03/0.08/0.12 kgC/individual, stratum IDs 2/1/0,
one shared PFT and the prescribed example environment/optics. All Norman
outputs matched Fortran at the existing FP64 fixture tolerances. Setting
each cohort's density to `0.2 / crown_area` gave valid dense columns
(maximum raw radiative error 4.4e-10; patch GPP approximately 1.09856e-8
kgC/m2/s). Densities 0.005/0.01/0.03 instead produced a large-gap case with
raw radiative error approximately 0.698 in the source and port. It remains
invalid under the 0.15 conservation limit. This was a manual source check,
separate from the persistent two-stratum geometry regression fixtures.
The radiation fixture generator now accepts explicit reference cases/output
paths and has the source three-stratum harness capacity for such audits.

The `--two-strata` example assigns the larger cohort to the top stratum and
the smaller one below, retaining the same warm forcing and root/PFT tables.
Plant/soil state, conductance memory and carbon allocation carry across
midnight. Its independent trajectory journals cover plant carbon, column
water and heat. `--gradient` additionally checks final leaf-carbon sensitivity
to Vcmax through the selected number of days.

The two-day forward run completed 96 accepted substeps each day. Results:

| Quantity | Result |
| --- | --- |
| Daily GPP, kgC/m2 patch | approximately 0.00165310, 0.00165187 |
| Final diameters, cm | approximately 10.00550043, 15.00440674 |
| Final top-soil temperature, K | 294.87355145432923 |
| Whole-trajectory carbon residual, kgC/individual | 8.867906409193438e-15 |
| Maximum interval water residual, mm | 2.134958876354176e-13 |
| Maximum interval energy residual, W/m2 | 2.116034734677265e-6 |
| Whole-trajectory water residual, mm | 3.872457909892546e-13 |
| Whole-trajectory mean energy residual, W/m2 | 3.3513508107582175e-7 |
| Final leaf-carbon Vcmax derivative, AD | 8.635575493716291e-8 |
| Same derivative, finite difference | 8.63557484201416e-8 |

The through-two-day Vcmax derivative includes land feedback, daily carbon
allocation, source-ordered geometry and root-conductance memory. Its relative
AD/finite-difference difference is below 0.001%. These remain selected warm,
fixed-topology checks, not historical replay or topology derivatives.

## Remaining scope

Stratum IDs remain fixed. Competition, promotion/demotion, spread changes,
cohort/patch operations and structural-store transfer remain unported.
Topology/event derivatives and full cold-start vegetation are not established.
Cold optics flag the source negative-absorption buried-bin case; explicit
source compatibility can retain the source output while reporting that flag.
large-gap three-stratum configurations also require conservation/topology
audits before acceptance. See [canopy_aggregation.md](canopy_aggregation.md).
Selected intercepted-snow optics and optical memory now exist; ground-snow
optics, configured stability feedback, phenology/demography/soil processes and the
126-year cold-start replay remain required by the implementation plan.
The host schedules `SurfaceAlbedo` for the next step under `doalb`. The
original warm example recomputes radiation per record; the separate selected
clocked cold example is documented in [cold_canopy_optics.md](cold_canopy_optics.md).
