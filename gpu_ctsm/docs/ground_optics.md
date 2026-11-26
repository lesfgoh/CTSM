# Ordinary-soil ground optics and source scheduling

`biogeophys.ground_albedo` ports the ordinary soil/crop branches of
`SurfaceAlbedoMod` and the corresponding `SurfaceRadiationMod` transmission
and absorption formulas. Soil albedo uses the pinned 8- or 20-class wet/dry
tables and `min(wet + max(0.11 - 0.40*water_volume, 0), dry)`. Color is one
based. `soil_albedo_from_state` includes liquid/1000 and ice/917 in first-layer
water volume; frozen ordinary soil does not select the separate land-ice law.

The supplied Panama surface file contains `SOIL_COLOR=17` and
`mxsoil_color=20`. `load_site_static` now exposes these as separate fields,
validates their integer domain and preserves missing data as unresolved.
The scalar color is not inserted into the vertical soil-property arrays.
The demonstration still uses a declared synthetic color 10, not the site
configuration or a historical reconstruction.

Snow direct/diffuse VIS/NIR albedos are explicit radiative-transfer inputs.
The ground blend uses the source **albedo snow fraction**, independently of
the soil/snow/pond flux fractions. In this ordinary-soil branch, ponded area
uses soil optics; assigning a lake/water albedo to it would change the source.
This does not implement lake, wetland, land-ice or urban branches.

## Ground absorption and optical memory

Ground absorption uses the Norman response's transmitted direct flux and
transmitted diffuse flux, including scattering of direct light. It computes
soil and snow absorption independently from their spectral albedos. Pond
absorption equals the soil value. If snow has no resolved layer, or subgrid
fluxes are disabled, the source uses the common mixed ground absorption for
all tiles. `resolved_snow` is a current flux-stage input and can override a
cached optical snapshot; it is not an assumption that old layer topology
remains unchanged until the next albedo update.

`prepare_vegetated_land` can use this ground state to set the canopy's lower
optical boundary, distribute vegetated-tile absorption and compute bare-tile
absorption. `RadiationClock.ground` retains the per-surface optical snapshot
with the normalized response. Full albedo updates commit both atomically;
the first cold forced FATES-only update preserves the initialized ground
state, as in the host branch that skips `SurfaceAlbedo`. A mismatched mixed
albedo or optical-state structure cannot be committed.

`evolving_land_step(expected_ground_shortwave=...)` reports the difference
between actual flux-area-weighted absorption and the supplied optical
expectation as `shortwave_residual`. A discrepancy above 1e-6 W/m2 invalidates
the step. It is not compensated by changing the albedo, energy input or
water/heat stores. This exposes unsupported combinations of changing snow
area, optical memory and flux topology. Supplying a resolved-snow optical
state to the old phase-disabled prototype did expose such a mismatch; the
source-phase example below handles its tiny snow through the existing source
activation/collapse/Clapp-Hornberger path instead.

## Coupler scheduling

`albedo_schedule(nstep, nextsw_cday, caldayp1, coupler=...)` ports the source
NUOPC and LILAC decisions. On step one, NUOPC compares next solar day to the
next land calendar day within 1e-10; LILAC forces `doalb=False`. Subsequent
steps use the source `nextsw_cday >= -0.5` sentinel rule. These are coupled
clock inputs, not a rule to update whenever the sun is above the horizon.
The full orbital/calendar generator and atmosphere's solar-day schedule
remain required for historical host parity. Existing forcing solar geometry
is an explicitly declared approximation.

## Validation and runnable path

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_ground_optics_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/cold_vegetated_land.py --ground-optics
```

The fixture compiles extracted soil-table assignments, moisture correction,
snow blending, transmitted-light/absorption and fallback statements, plus the
NUOPC schedule branch. Six optical cases and five schedule cases record
source hashes, CTSM revision, compiler and prescribed snow-RT boundaries.
Additional checks cover batches, frozen-soil volume, parameter gradients,
ordinary-soil pond weighting, optical-state rollback and an explicit mismatch
between albedo and flux snow fractions. LILAC's distinct first-step rule is
also checked against its source condition.

Validation passed 5 coupled ground-optics tests in 411.05 s (including the
soil-water/next-albedo finite-difference gradient), 46 optical-clock/land
regressions in 476.53 s, and 9 forcing/soil-grid reader checks in 5.18 s.
The earlier combined ground-boundary/evolving-land selection passed 22 tests.
The last full-repository run remains the preceding 552-test baseline.

The example holds two fixed cohorts under synthetic 270 K forcing, starts
with 0.05 mm intercepted snow, updates ground optics every record using the
accepted soil state, and enables the existing Clapp-Hornberger snow phase
handling. Snow spectral albedos 0.8/0.5 direct and 0.75/0.45 diffuse are
prescribed inputs. This tests the RT interface, not SNICAR physics or a full
land cold start. The source snow fraction and resolved/unresolved state come
from the coupled land advance.

Observed two-record results:

| Quantity | Result |
| --- | --- |
| Accepted substeps | 6, 2 |
| Optical updates | 1, 2 |
| Next mixed ground albedo, VIS/NIR | 0.14, 0.28 after both records |
| End-of-record canopy snow, mm | approximately 0.03400658, 0.00818533 |
| Last pre-energy snow-cover diagnostic | approximately 0.69528558, 0.62361613 |
| Second-record cohort GPP, kgC/individual | approximately 0.00069442, 0.00096318 |
| Whole-trajectory water residual, mm | 4.551914400963142e-15 |
| Whole-trajectory mean heat residual, W/m2 | 3.026995626795623e-8 |

## Remaining scope

SNICAR's spectral optical tables, grain-radius/aerosol state, snow aging and
layer absorption still need to supply the snow RT boundary; prescribing snow
albedo does not complete that work. Arbitrary resolved/unresolved transitions
inside adaptive records, fully buried/bare vegetation, structural store
transfers and exact unsplit host ordering remain open. The optical mismatch
guard diagnoses combinations that are not supported yet. Dynamic vegetation,
soil biogeochemistry, the reconstructed cold-start replay and long-run
performance/gradients remain required by the implementation plan.

The five-band optics and aging files named by the pinned CTSM defaults are
now cached locally with SHA256/size pins in `fixtures/snicar_assets.json`.
They can be verified or fetched using
`gpu_ctsm/.venv/bin/python gpu_ctsm/tools/fetch_snicar_reference.py`.
These are reconstructed model-reference assets, not recovered experiment
archives. The corresponding SNICAR numerical port is still required.
