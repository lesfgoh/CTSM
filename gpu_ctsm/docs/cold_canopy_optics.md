# Intercepted snow and radiation memory

The normalized Norman response and its geometry now have an explicit
`state.radiation.RadiationClock`. The clock is an immutable JAX PyTree, so a
caller can carry it alongside land, plant and root-conductance state. It is
advanced once at a **completed host record**, outside adaptive land trials.
The next record uses the committed normalized coefficients and the current
record's incident shortwave. Current exposed LAI and canopy-area profiles
combine with the cached sun fraction and absorbed-light coefficients, as in
`FatesRadiationDriveMod:FatesSunShadeFracs`.

`cold_radiation_clock` initializes the selected optical boundary with the
host `SurfaceAlbedoType` cold defaults: ground/patch albedo 0.2, zero canopy
absorption, and unit ground transmission, alongside zero FATES layer-light
diagnostics. This is **optical memory initialization**, not initialization of
land, plant, snow, soil or demographic stores. The first completed record of
a cold run forces a normalized FATES update even when `doalb` is false. In
that special source branch, `SurfaceAlbedo` is not called, so the previously
initialized ground albedo remains in use. A normal `doalb` update instead uses
the explicitly supplied next ground albedos. The caller supplies the host
schedule flag, next-step zenith and next ground albedos; they are not inferred
from record number or synthesized from forcing.

`update_radiation_clock` holds coefficients on unscheduled records and
rejects an incomplete record or invalid scheduled candidate without advancing
the clock. `commit_clocked_interval` atomically commits both the complete
land interval and its next optical state. On failure it restores both input
states; the returned diagnostic flux totals describe an uncommitted attempt
and must not be consumed. Fixed-capacity PyTree shapes are required; structural
topology transitions and their radiation-memory remapping remain future work.

## Snow diagnostics and area

`canopy_wet_fractions` exposes `CanopyHydrologyMod:BulkDiag_FracWet` without
advancing interception. When a canopy fraction is supplied, its liquid/snow
stores are per column and are divided by the canopy fraction exactly once;
LAI/SAI and the resulting wet/dry/snow fractions are per vegetated area.
Snow cover is based on the post-interception, post-unloading solid store
**before** the canopy energy solve. Unexposed vegetation has zero wet/dry
fractions, but the source does not overwrite `fcansno`; callers can supply
`previous_snow_cover` explicitly. The interception API forwards that value.

The selected clocked example carries root conductance and the most recent
accepted pre-energy snow-cover diagnostic in `VegetationMemory`. Rejected
substeps cannot update either. The clock then uses that diagnostic at the
end of the host record. Its adaptive implementation re-evaluates interception
within accepted substeps; this does **not** yet establish identical ordering
to a single unsplit CTSM host step. The host scheduler, source first-step
land/vegetation initialization, state transitions to fully buried/bare cover,
and changing PFT/cohort topology remain open.

## Source results and physical quality

The default `norman_radiation(..., validity_policy='strict')` continues to
reject nonconvergence, source raw-budget errors above 0.15 and out-of-bound
physical results. The explicitly selected `validity_policy='source'` permits
finite, converged results from the source albedo-correction path while still
validating input domains. `NormanOutput.physical_valid` always reports the
strict checks independently of the policy, and `raw_budget_error` remains
available. Cached source-policy output is rejected by a later strict-policy
consumer when `physical_valid` is false. The policy is static under JIT.

This preserves the compiled Fortran result for the buried-layer case, where
the source produces negative leaf absorption. `ConvertPar` still returns zero
for nonpositive absorbed light; the normalized solver output itself is not
clipped. The three-stratum large-gap case similarly retains its source albedo
correction and its large raw error. Opting into source compatibility does
not make either result physically accurate; quality flags and raw errors must
be retained in any historical comparison. Source policy still rejects
nonconverged or nonfinite numerical results and therefore is not a claim of
unrestricted source-host parity.

## Reproducible checks

```sh
gpu_ctsm/.venv/bin/python gpu_ctsm/tools/generate_canopy_wet_fixture.py
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/cold_vegetated_land.py
```

Five compiled source wet-diagnostic cases include dry, wet, saturated and
unexposed foliage with a retained prior diagnostic. Earlier compiled
interception and Norman fixtures remain regression references. Tests cover
column/local conversion, source-compatible and strict optical validity,
cold initialization, first-step ground-albedo ordering, scheduled updates,
held snapshots, invalid-step rollback and derivatives.

The current focused radiation/interception suite passed **33 tests in
38.77 s**, including the five new compiled wet-diagnostic cases. The two
coupled cold-record/gradient tests passed **2 tests in 143.51 s**; a broader
canopy/root/land selection passed 32 tests in 104.19 s. The last complete
repository run was the preceding **552-test** multi-stratum baseline; it was
not repeated for this increment.

The synthetic example starts with prescribed 0.05 mm intercepted snow and
two fixed cohorts; it is not the experiment's cold start. It holds a
representative 270 K daytime forcing for two 1800-second records and supplies
`doalb=False`: the first record performs the source cold-start forced update,
and the second holds that response. It uses prescribed shared ground albedos,
not prognostic snow/pond optical albedo. The physically consistent specific
humidity is 0.002 kg/kg; density and potential temperature follow the forcing
adapter's formulas. No plant daily allocation is performed in these two
records.

| Quantity | Result |
| --- | --- |
| Accepted substeps | 14, 24 |
| Optical updates after each record | 1, 1 |
| Last accepted pre-energy snow-cover diagnostic | approximately 0.67915522, 0.56584341 |
| End-of-record canopy snow, mm | approximately 0.03416047, 0.00972706 |
| Integrated cohort GPP, kgC/individual | 0, 0; then approximately 0.00071059, 0.00098540 |
| Whole-trajectory water residual, mm | -1.4094281297616362e-13 |
| Whole-trajectory mean heat residual, W/m2 | 1.7608826359113057e-7 |

The coupled regression also rejects an invalid next zenith without committing
land or optical state, and compares the derivative of next optical albedo with
respect to initial canopy snow against finite differences within 0.5%.
These are short, fixed-topology, prescribed-optics checks; they do not establish
full cold-season behavior or agreement with the archived monthly outputs.
