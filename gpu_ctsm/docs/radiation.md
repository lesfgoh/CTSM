# Norman radiation interface

The JAX implementation follows local FATES `FatesNormanRadMod.F90`, with
shortwave application from `FatesRadiationDriveMod.F90` and absorbed-PAR
conversion from `FatesPlantRespPhotosynthMod.F90`. Source and compiler metadata
are recorded in `fixtures/radiation_reference.json`.

## Inputs and array ownership

`radiation.NormanInputs` is a JAX PyTree. Enable FP64 before creating inputs.
Leading axes broadcast over independent members/sites/patches.

| Fields | Trailing axes | Units / convention |
| --- | --- | --- |
| `exposed_lai`, `exposed_sai` | canopy, PFT, leaf | m2 leaf/stem per m2 crown footprint |
| `canopy_area` | canopy, PFT, leaf | normalized footprint fractions of vegetated patch |
| `nrad` | canopy, PFT | integer active prefix count; no endpoint slot in public arrays |
| Leaf/stem reflectance/transmittance | PFT, band | fractions; bands VIS, NIR |
| `orientation`, `clumping` | PFT | FATES orientation and clumping parameters |
| Ground albedos | band | direct and diffuse fractions |
| `canopy_snow` | scalar | snow-covered canopy fraction |
| `coszen` | scalar | cosine solar zenith |

Canopy strata are actual physical strata, ordered top to bottom. They cannot
be padded arbitrarily: the final stratum has a special ground/gap boundary.
PFTs and leaf layers may be padded. Absent columns have count zero. Each
occupied column's count defines a contiguous prefix and its canopy area must
be positive and nonincreasing along that prefix. Upper-stratum top areas sum
to one; lower-stratum top areas may sum to less than one. This describes the
vegetated patch area, before host mixing with bare ground.

Inactive leaf/PFT payloads may be NaN and are sanitized before nonlinear
calculations. Count overflow and invalid geometry return `valid=False`;
incorrect shapes or noninteger count dtype raise `ValueError`. No arrays are
silently truncated and accepted as valid. A completely bare patch returns
ground albedo and absorption explicitly.

## Numerical behavior and outputs

`norman_radiation` solves unit direct and diffuse forcing for both bands.
Outputs with `stream, band` axes use direct/diffuse and VIS/NIR ordering.
`leaf_absorption` instead ends in `stream, sunshade` and covers the visible
band only. It is absorbed radiation in leaves per unit incident visible
radiation; canopy snow and stems are included in `canopy_absorption`, but not
in `leaf_absorption`.

The kernel preserves the source's:

- nine-angle diffuse transmittance quadrature;
- crown-taper direct-beam, sunlit-fraction and diffuse recurrences;
- inter-stratum mixing and final understory gap terms;
- downward/upward scattering sweeps, tolerance 1e-9 and cap of 50 iterations;
- residual-to-albedo correction, including the source's threshold branches.

Sunlit depth follows the executable source (half the first vegetation layer,
then each full subsequent layer). It is not replaced by a different midpoint
rule. `sin(solar elevation)` is reduced algebraically to clamped `coszen` to
avoid an undefined automatic derivative through `acos` at zenith. The output
agrees with source fixtures within the FP64 regression tolerance.

A fixed 50-step JAX loop freezes each stream/band at its original stopping
criterion. This supports reverse-mode differentiation; it does not provide
an implicit scattering gradient. Counts, validity flags, clipping boundaries,
night transitions, convergence iteration changes and albedo-repair thresholds
are piecewise or discrete. Finite-difference checks use interior conditions.

Inspect both `raw_budget_error` and `albedo_correction`. The corrected albedo
can close the radiation budget even when the raw crown-taper calculation has
a residual. A residual larger than 0.15, nonconvergence or unphysical output
bounds invalidate the result. This failure flag is deliberately stricter than
the source's ability to repair a large error and continue.

At `coszen<=0`, output uses the host driver's night defaults: no absorption or
transmission, albedo one, zero sunlit fractions. These normalized defaults
must be paired with zero incident shortwave. Shaded leaves can still respire
when the coupled canopy evaluator is called at night.

## Shortwave application and leaf coupling

`apply_shortwave(inputs, output, direct_shortwave, diffuse_shortwave)` accepts
explicit VIS/NIR W/m2 arrays. It returns reflected, canopy-absorbed and
ground-absorbed energy per m2 vegetated ground, corrected/raw budget residuals,
and per-layer sun/shade area, absorbed PAR and photons per m2 leaf per second.
Leaf area includes canopy-area weighting before conversion, matching FATES.
`ConvertPar` returns zero for area <=1e-10 or nonpositive absorbed PAR.

BCI's `FSDS` is broadband incident shortwave; it does not specify the two
bands and direct/diffuse partition. A forcing adapter must explicitly derive
those components using the selected host configuration. Solar geometry,
optics, ground albedo and canopy structure also remain explicit inputs.

`driver.radiation_canopy.solve_norman_canopy` maps radiation tables to cohorts
using zero-based canopy/PFT indices, replaces the leaf solver's PAR, and
propagates mapping, radiation and physiology failures. Optional cohort leaf
counts allow a cohort to occupy a prefix of its group's radiation layers.
Out-of-range counts invalidate the patch. The passed biochemical capacities,
respiration and environment must already match those cohort/layer axes.

## Validation and current scope

The fixture generator compiles the unchanged extracted scientific subroutine
with a minimal host-type/constants/logging wrapper and bounds checking. Cases
cover full/tapering crowns, multiple PFTs and strata with understory gaps,
unequal active counts, snow, low sun and inactive columns. Tests compare
sunlit fractions, leaf absorption, canopy/soil absorption, albedos and ground
transmission. Additional tests check raw/corrected budgets, masked values and
gradients, batched day/night behavior, the 50-iteration failure flag and
finite differences through radiation -> nitrogen profiles -> leaf -> patch
GPP. The runnable example uses synthetic inputs.

Validation is against the pinned local source on CPU. The historical ELM
configuration is still unknown. Fixed-transfer canopy energy, longwave exchange, wet-store limits and host
boundary conductance are now implemented (see [canopy_energy.md](canopy_energy.md)).
Atmospheric stability feedback is available through the surface-layer driver;
an unfrozen soil-column baseline is now available (see [soil_column.md](soil_column.md)).
Full soil/snow and surface-water processes remain necessary for a land timestep. GPU throughput and reverse-mode memory
for long simulations have not been measured.
