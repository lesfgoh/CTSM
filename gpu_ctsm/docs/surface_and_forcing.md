# Atmospheric stability and site-input adapters

The canopy can now solve surface-layer stability together with foliage energy,
canopy-air temperature and humidity, while soil state and vegetation structure
remain prescribed. Host-side readers load the supplied site inputs and preserve
source metadata. This is a fixed-structure canopy experiment boundary, not an
implementation of the full land timestep or the 126-year ecosystem spin-up.

## Surface-layer model

`biogeophys.surface_layer` implements the CTSM `FrictionVelocityMod` unstable
momentum/scalar functions, neutral/stable profiles, strongly unstable/stable
profile branches and `MoninObukIni`. Separate forcing heights and roughnesses
for wind, heat and moisture are supported. The source's .333 exponents and
transition constants are preserved. Unused branches are sanitized before logs,
roots and fractional powers so AD is finite in the selected physical branch.

`roughness_zeng_wang` ports the ZengWang2007 canopy-density blend. Base canopy
displacement/roughness remain structural inputs; Meier2022 is not implemented.
The forcing-height convention is mandatory: `host_offset` adds displacement
plus roughness to supplied heights as in the host; `above_ground` keeps actual
measurement heights. These choices must not be interchanged silently.

`driver.surface_canopy.solve_surface_canopy` solves five independent unknowns
per patch: foliage T, canopy humidity, canopy-air T, wind-height zeta and
stability-adjusted wind. Each trial updates surface profiles, leaf/ground
resistances, optional undercanopy stability/litter resistance, physiology,
longwave and heat/water exchange. The buoyancy calculation uses `forc_th`
(potential temperature) separately from the `thm` used by the sensible network.
Convective wind, stable zeta clipping and unstable bounds follow CanopyFluxes.

The root uses an implicit 5x5 derivative, including nested leaf CO2 physics.
Energy and humidity residuals must satisfy 1e-5 W/m2 and 1e-9 kg/kg; air-T,
zeta and wind residuals must satisfy 1e-6 in their respective units. The
configured cap is 60 Newton updates. Counts, sign changes and clipping are
piecewise. The original history-dependent four-sign-flip fallback, alternating
iteration order and thermal-step truncation corrections are not reproduced.
Near-neutral branches can fail to find a consistent root; inspect `valid`,
residuals and iteration counts rather than accepting an iteration cap.

Store changes remain proposals computed once from converged fluxes. Commit
only when the final coupled `valid` is true. No interception or evolving soil
calculation is performed. Biomass heat storage and plant hydraulics remain
outside the supported configuration.

Run the synthetic day/night and gradient demonstration:

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/surface_canopy.py
python gpu_ctsm/tools/generate_surface_fixture.py
```

The fixture compiles extracted source similarity functions, initialization,
profiles, roughness blend and buoyancy/wind feedback with small type/import
adapters. It tests physical expressions rather than the original full host
iteration. Further tests check the joint root's closure, gradients, stable
night/unstable day, batched independent patches and failure propagation.

## Forcing archive reader

`io.load_forcing` reads selected consecutive files without loading history.
It requires one site, no-leap calendars, physical values, expected units and
complete hourly records centered on half hours. Monthly time origins are
rebased onto seconds since 2003-01-01. Float32 timestamp roundoff is snapped
within one second; gaps/duplicates, masked records and changing sites fail.

`resample_forcing` supports an integer subdivision of the hourly interval.
Precipitation and shortwave are held as interval means, conserving their time
integrals. States may be explicitly held or linearly interpolated between
centers, with endpoint holds at the outer edges. These are selected offline
interpretations, not recovered ELM stream settings. `recycle_times` maps an
advancing model calendar to the 14-year no-leap cycle; the experiment schedule
still specifies nine spin-up cycles and a tenth evaluation cycle.

`load_site_static` checks surface/domain coordinates and active-cell fractions.
It preserves all ten input soil layers, source units and monthly surface-PFT
arrays. KSAT's file unit label is `unitless`; the reader does not invent a
hydraulic unit conversion or a mapping to the 15 history layers. Monthly
vegetation is not a FATES cohort/patch state. The metadata explicitly records
`initial_state=False`.

`load_parameter_table` reads the corrected 38-column CSV while retaining the
unresolved fmax/slope pair and positional-only ensemble membership. It does
not guess application order or map rows to history member IDs.

## Explicit atmospheric conversion policy

`driver.forcing.ForcingPolicy` requires:

- archive clock basis (`UTC` or `local_standard`) and UTC offset;
- solar geometry (`circular_365` approximation or provided declination);
- explicit visible-band and diffuse fractions;
- provided longwave or an explicitly chosen constant;
- atmospheric CO2 in ppm and a night-shortwave policy.

The circular orbit assumes 23.44-degree obliquity, a day-80 equinox and no
solar equation of time. It does not reproduce the host's orbit-year and
interval-averaged zenith calculation. Supplied declination may replace that
approximation; the clock convention must still be selected. The source files
lack a clock-basis attribute. The observed daytime shortwave pattern is
consistent with UTC, but that is not author-confirmed configuration metadata.

The current radiation partition is an explicit chosen fraction, not a
recovered DATM decomposition scheme. Constant longwave is only a demonstrator;
it is not inferred from missing meteorology. To reproduce historical fluxes,
replace these choices with documented inputs/host recipes when available.
Nighttime nonzero FSDS is either rejected through the valid flag or set to
zero with discarded energy reported. Raw FSDS remains in the reader result.

`prepare_arrays` is pure JAX. It produces direct/diffuse VIS/NIR, ideal-gas
moist-air density, atmospheric partial pressures and dry potential temperature
using explicit Rd/cp and a 100000 Pa reference. Height-dependent host `thm`
correction belongs after surface geometry is known. `prepare_forcing` retains
a JSON-serializable manifest of source files, units/calendar and policies.

## Actual-data demonstration

Install optional data dependencies with `pip install './gpu_ctsm[test,data]'`.
From the checkout root:

```sh
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/site_forcing.py \
  --manifest gpu_ctsm/data/generated/site_adapter_manifest.json
```

This reads a month of actual BCI forcing, resamples to 30 minutes, reads the
surface/domain and 1,000-row table, and evaluates one daytime record through
Norman radiation, physiology, surface-layer feedback and energy. It deliberately
uses a synthetic fixed canopy and prescribed ground T/q, with illustrative
UTC, 50/50 band/diffuse partition, 400 W/m2 longwave and 400 ppm CO2 choices.
The generated manifest identifies all of them and records unknown mappings.
It is an adapter demonstration, not monthly ELM regression or calibration.

The full local archive has been checked for 168 consecutive monthly files and
122,640 hourly records over 2003–2016. Unit tests use small synthetic NetCDFs;
local-archive checks skip when local-only data are absent. Generated large-data
products/manifests stay under ignored `data/generated/`.

Soil vertical-grid and unfrozen thermal/water kernels are now available; see
[soil_column.md](soil_column.md). Surface hydrology, phase change and full
cold-start construction remain before longer physical land trajectories.
GPU performance, long-run gradient conditioning and historical ELM agreement
remain unmeasured.
