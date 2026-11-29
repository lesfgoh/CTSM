# ELM-FATES reference data

This document describes the complete local reference dataset under
`gpu_ctsm/data/reference/`, inspected on 2026-11-02. The folder contains a
single-site Barro Colorado Island (BCI), Panama experiment: atmospheric
forcing, spatial and surface inputs, a 1,000-member parameter ensemble,
observations, ELM-FATES history output, and the three Cheng et al. papers that
describe the experiment and its later calibration extensions.

The files serve three different purposes:

- **Model inputs** define meteorology and static site properties.
- **Model output** provides regression targets for a compatible ELM-FATES run.
- **Observations** support scientific evaluation and calibration; they are not
  exact numerical regression targets.

The dataset is useful, but it is not yet a self-contained reproducibility
bundle. In particular, it lacks a restart/initial-state file, the complete
ELM/FATES run configuration, and an authoritative machine-readable parameter
manifest. The papers resolve the scientific identities of the 38 ensemble
columns collectively, although the supplied text header is malformed and two
same-range orderings cannot be distinguished from the papers alone.

## Folder inventory

The folder occupies about 2.6 GB and contains 191 data or document files plus
two macOS metadata files (`.DS_Store` and `DS_Store`).

```text
reference/
├── Cheng_etal_ELMFATES_1000ensm_clm2h0.nc
├── Parameters_1000simulations_38parameter_values_200815.txt
├── Parameters_1000simulations_38parameter_values_corrected_header.csv
├── Paper_Cheng_etal_2022_JAMES.pdf
├── Paper_Cheng_etal_2023_WRR.pdf
├── Paper_Cheng_etal_2024_JAMES.pdf
├── SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc
├── domain_1x1_Panama_ELM_c200422.nc
├── Climate_Forcing/
│   └── 2003-01.nc ... 2016-12.nc       # 168 monthly files
└── observations/
    ├── obs_{GPP,LE,SH,SM}_BCI_2013_2016_hourly.txt
    ├── obs_{GPP,LE,SH,SM}_BCI_2013_2016_daily.txt
    ├── obs_Runoff_BCI_2013_2016_daily.txt
    ├── obs_{GPP,LE,SH,SM,Runoff}_seasonal_mean_BCI.txt
    └── obs_TreeSize_seasonal_mean_BCI.txt
```

| Data group | Role | Needed for |
| --- | --- | --- |
| Climate forcing | Time-varying model input | Forcing-reader tests and offline trajectories |
| Domain file | Grid geometry and active-cell mask | Reconstructing the original ELM case; usually reducible to constants in a standalone one-site model |
| Surface file | Soil, land-cover, and site properties | Initializing soil and land-surface calculations |
| Parameter ensemble | Per-member perturbed parameters | Replaying the 1,000-member ensemble once all columns are identified |
| History file | ELM-FATES model output | Monthly forward-model regression and ensemble diagnostics |
| Observations | Independent measurements/processed products | Calibration and scientific evaluation |
| Papers | Experiment definitions and scientific provenance | Interpreting parameter columns, spin-up, and later calibration designs |

## Associated papers

The papers form a sequence, but they do not describe interchangeable datasets:

- `Paper_Cheng_etal_2022_JAMES.pdf`, DOI
  [10.1029/2021MS002603](https://doi.org/10.1029/2021MS002603), is the primary
  reference for the supplied 1,000-member Latin-hypercube ensemble. Its Table 1
  defines the hydrological and plant-trait parameters and their bounds, and
  Section 2.4 describes the five-layer soil aggregation and ensemble design.
- `Paper_Cheng_etal_2023_WRR.pdf`, DOI
  [10.1029/2022WR032945](https://doi.org/10.1029/2022WR032945), is a follow-on
  surrogate-optimization study. It reduces the calibration problem to 19
  independent parameters. Its Table 2 fixes late-PFT traits relative to the
  early PFT and fixes vertical ratios for `BSW`, `KSAT`, and `WATSAT`; those
  fixed ratios describe the later optimization, not the original 1,000 LHS
  rows.
- `Paper_Cheng_etal_2024_JAMES.pdf`, DOI
  [10.1029/2023MS004195](https://doi.org/10.1029/2023MS004195), extends the
  calibration to multi-objective optimization of PFT coexistence and applies
  the calibrated model to clear-cut recovery. It uses the 2022 LHS ensemble as
  a comparison rather than creating the supplied table.

Use the 2022 paper when interpreting this reference output. Use the 2023 and
2024 papers to understand later parameter reductions and calibration choices;
do not apply their fixed ratios retroactively to every row of the 2022 table.

## Climate forcing

`Climate_Forcing/` contains one NetCDF file per month from January 2003 through
December 2016. Each file contains hourly records on a one-cell grid. The
calendar is `noleap`; January has 744 records and February has 672 records,
including February 2016. The full sequence therefore represents 14 × 8,760 =
122,640 hourly forcing steps.

The site coordinate is 9.153° N, 280.1539° E. The longitude is equivalent to
-79.8461° when represented on the -180° to 180° convention used by the surface
file.

| Variable | Units | Use |
| --- | --- | --- |
| `TBOT` | K | Air temperature |
| `PSRF` | Pa | Surface pressure |
| `QBOT` | kg/kg | Specific humidity |
| `RH` | % | Relative humidity; redundant with `QBOT` for most model interfaces |
| `WIND` | m/s | Wind speed |
| `FSDS` | W/m² | Incident shortwave radiation |
| `PRECTmms` | mm/s | Precipitation rate |
| `ZBOT` | m | Observation/reference height |
| `LATIXY`, `LONGXY` | degrees | Site coordinates |

For the current leaf port, only pressure, humidity, temperature, and a
radiation input are directly relevant. `FSDS` is incident broadband shortwave,
not absorbed leaf PAR, so it cannot be passed directly to `solve_leaf`; canopy
radiation and unit conversion must first produce absorbed PAR. Wind is likewise
an upstream input to the boundary-layer conductance calculation rather than the
leaf solver's `gb` value.

Testing does not need all 168 files initially. One daytime and one nighttime
record from a representative file are sufficient for schema, unit-conversion,
and JIT-shape tests. A complete year is appropriate for seasonal integration;
all 14 years are needed only for reproducing the supplied experiment.

The files record their processing provenance in global attributes. The source
acknowledgement names the Smithsonian Tropical Research Institute and Steve
Paton, and states that the time series underwent QA/QC, gap filling, and hourly
aggregation before ELM formatting.

## Domain and surface inputs

`domain_1x1_Panama_ELM_c200422.nc` defines one active land cell. Its center is
9.153° N, 280.1539° E, with `mask = 1` and `frac = 1`. It also contains cell
vertices and area. This file is required by the original ELM driver but most of
its contents can become static metadata in a standalone one-site JAX model.

`SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc` contains the physical site
description. The most relevant fields for the planned GPU port are:

- ten-layer soil texture: `PCT_SAND`, `PCT_CLAY`, and `ORGANIC`;
- soil hydraulic properties: `KSAT`, `BSW`, `WATSAT`, and `SUCSAT`;
- land fractions and masks: `LANDFRAC_PFT`, `PFTDATA_MASK`, `PCT_NATVEG`, and
  other land-unit fractions;
- monthly vegetation fields: `MONTHLY_LAI`, `MONTHLY_SAI`,
  `MONTHLY_HEIGHT_TOP`, and `MONTHLY_HEIGHT_BOT`;
- site location and topography: `LATIXY`, `LONGXY`, `AREA`, and `TOPO`.

The surface file contains many urban, lake, wetland, fire, and phosphorus
fields that are outside the first fixed-structure leaf/canopy scope. They should
be retained for provenance but do not need to enter early JAX test fixtures.

The file's hydraulic fields describe ten layers, whereas the history file has
15 `levgrnd` levels. Do not compare these arrays by raw index without using the
model's vertical-grid construction. Also determine whether the ensemble table
overrides the base `KSAT`, `BSW`, `WATSAT`, and `SUCSAT` values before using the
surface values as expected inputs. Section 2.4 of the 2022 study confirms
that ten hydraulic layers spanning approximately 3.4 m were aggregated
into five parameter groups. It refers to Figure S1 for the group boundaries,
so the main paper alone does not establish the layer-to-group vector.

## Parameter ensemble

`Parameters_1000simulations_38parameter_values_200815.txt` is comma-separated
despite its `.txt` extension. It has 1,000 data rows, matching the history
file's `sfc = 1000` dimension, and 38 numeric values per row.

`Parameters_1000simulations_38parameter_values_corrected_header.csv` is a
local, value-preserving copy with a 38-field header. Its data rows are byte-for-
byte identical to the original. It uses `fmax_or_slope_col21` and
`fmax_or_slope_col24` until those same-range columns are resolved, and follows
the conventional paper order for the forward-equivalent `roota`/`rootb` pairs.
Use this copy in parsers while retaining the original as the provenance
artifact.

The header is malformed: it contains only 22 names. Its first 20 names correctly
cover five layers each of `ksat`, `bsw`, `watsat`, and `sucsat`, but its final
`roota,rootb` labels do not describe columns 21 and 22. The actual root-profile
parameters occur in columns 35--38. The 2022 paper's Table 1, the 2023 paper's
Tables 1--2, and the observed numeric ranges jointly recover the expanded
38-value schema:

| Columns | Identity | Paper bounds / units |
| ---: | --- | --- |
| 1--5 | `ksat1`--`ksat5` | 0.00001--0.02 mm/s |
| 6--10 | `bsw1`--`bsw5` | 1--30, unitless |
| 11--15 | `watsat1`--`watsat5` | 0.35--0.6 m3/m3 |
| 16--20 | `sucsat1`--`sucsat5` | 50--350 mm |
| 21 and 24 | `fmax` and `slope`, probably in that order | both 0.01--0.9, unitless |
| 22 | `fover` | 0.1--5.0 1/m |
| 23 | `fdrain` | 0.5--5.0 1/m |
| 25--26 | `vcmax_early`, `vcmax_late` | 10--106 and 7.7--95 umol CO2/m2/s |
| 27--28 | `slatop_early`, `slatop_late` | 0.007--0.039 and 0.005--0.037 m2/g C |
| 29--30 | `mort_early`, `mort_late` | 0.01--0.1 and 0.004--0.06 1/yr |
| 31--32 | `turnover_early`, `turnover_late` | 0.1--1.5 and 0.2--4.0 yr |
| 33--34 | `wood_density_early`, `wood_density_late` | 0.2--1.0 and 0.3--2.0 g/cm3 |
| 35--36 | first root-profile pair, probably `roota_early`, `roota_late` | 0.1--8.0 and 0.07--7.5 1/m |
| 37--38 | second root-profile pair, probably `rootb_early`, `rootb_late` | 0.1--8.0 and 0.07--7.5 1/m |

The turnover columns represent both leaf and root turnover: the 2022 paper says
they were set equal within each PFT. Thus the 38 stored values expand more model
fields than their column count might initially suggest.

There are two residual ordering ambiguities:

- Both `fmax` and `slope` have the same published bounds, and neither paper
  documents their CSV serialization order. The order `fmax` at 21 and `slope`
  at 24 is consistent with the surrounding runoff parameters and is likely,
  but remains provisional.
  Across all 1,000 rows, column 21 spans 0.0104485–0.9065515
  and column 24 spans 0.010445–0.899555. The small overshoot of
  the common published upper bound in column 21 cannot identify either
  field. Confirm the mapping against the input assignment or a labeled
  parameter manifest before using it for a scientific comparison.
- The bounds and early/late relationships identify columns 35--38 collectively
  as the two `roota`/`rootb` PFT pairs, but cannot prove which pair is `roota`
  and which is `rootb`: the papers give both parameters the same bounds. The
  ordering shown above follows the papers' presentation order, not independent
  file metadata.

The archived hydrologic diagnostics strongly support positional member
order. Across 168 months, ranking all 1,000 candidate rows by the joint mean
absolute log error in `FSAT` and `QDRAI` put the positional row first for
792 members and in the top five for 891. The predictions used monthly
`ZWT` and columns 21–24 as `fmax`, `fover`, `fdrain`, and slope in degrees.
Among positional rows, the maximum positive log residual was 0.000020.
This one-sided result is consistent with averaging an exponential of
subdaily depth before writing monthly history. Within-month depth variability
affects the ranking. Direct confirmation still requires original member IDs.

The root-pair ambiguity has no effect on forward model results. CTSM and FATES use
the Zeng cumulative root profile
`1 - 0.5 * (exp(-roota*z) + exp(-rootb*z))`, which is symmetric under exchange
of `roota` and `rootb`. It matters only for reproducing the authors' parameter
labels or comparing name-specific sensitivities. Preserve the two pairs under
neutral names in a strict loader until the generation/application script is
available, or adopt a documented conventional order for forward simulation.

Consequences for testing:

- Columns 1--20, 22--34, and the collective identity of 35--38 can be assigned
  with high confidence.
- Keep columns 21 and 24 as explicitly unresolved `fmax_or_slope` fields in a
  strict loader rather than silently choosing an order.
- Keep columns 35--38 as two neutral early/late root-profile pairs if exact
  author-side labels matter; swapping the pair names does not change the root
  profile or forward result.
- The 1,000 rows probably align positionally with the 1,000 history members,
  but neither file contains a usable member ID. This alignment needs
  confirmation from experiment metadata. All 1,000 values of the NetCDF
  `sfc` coordinate are zero, and the static longitude, latitude, topography,
  grid area, land fraction and masks are constant across the member axis.
- A corrected header or generation script is still required to settle columns
  21/24, recover the authors' `roota`/`rootb` label order, and independently
  confirm row-to-`sfc` alignment before exact labeled ensemble replay.

This table is unnecessary for leaf-kernel unit tests with explicit inputs. It
becomes necessary for parameter-sensitivity tests and reproduction of the
full ensemble.

## ELM-FATES history output

`Cheng_etal_ELMFATES_1000ensm_clm2h0.nc` is a 2.6 GB NetCDF-3 64-bit-offset
history file. It contains 409 declared variables, including coordinates and
FATES mapping variables.

| Property | Value |
| --- | --- |
| Records | 168 monthly means |
| Model period | January 2129 through December 2142 |
| Time convention | `days since 2003-01-01`, `365_day` |
| Ensemble dimension | `sfc = 1000` |
| Grid dimension | `lndgrid = 1` |
| Soil output levels | `levgrnd = 15` |
| Missing value | `1.e36` for numeric science fields |

`time_bnds` contains each monthly averaging interval; `time` is stored at the
end of the interval. Most science fields use `cell_methods = "time: mean"`.
Mask `1.e36` before reductions, losses, or plots.

The first history bound is day 45,990, exactly `126 × 365` days after
2003-01-01. **Dr Cheng confirmed**, as reported by the user on 2026-11-03,
that initialization was a cold start followed by nine repetitions of the
14-year forcing before the final run. Thus model years 2129–2142 are the tenth
forcing cycle, corresponding to meteorological years 2003–2016. These dates
do not describe future climate, and 2142 is not the number of spin-up years.

The original restart/configuration artifacts were not archived and are not
available. Reconstruct a documented cold-start procedure from pinned source;
do not wait for a historical restart or substitute monthly means for initial
state. The cold-start method is confirmed, but its exact historical defaults
and all run settings are not recovered. A reconstructed run should save its
own evaluation-start checkpoint at 2129-01-01 and its final checkpoint at
2143-01-01. See [the implementation plan](implementation_plan.md) for sequencing,
package layout and the distinction between local-source numerical parity and
scientific comparison with this historical ELM dataset.

Most scalar outputs have shape `(time, sfc, lndgrid) = (168, 1000, 1)`. Soil
fields add `levgrnd`. FATES distribution fields add size, age, height, canopy,
fuel, or flattened combined-class axes. Decode combined axes with their map
variables, such as `fates_pftmap_levscpf` and `fates_scmap_levscpf`, rather than
assuming index order.

The `sfc` coordinate values are all zero and are not member identifiers. Treat
`sfc` as a positional ensemble axis until a member manifest is available.

### Useful regression outputs

| Stage | Variables | Interpretation |
| --- | --- | --- |
| Canopy carbon | `FPSN`, `FPSN_WC`, `FPSN_WJ`, `FPSN_WP`, `GPP` | Monthly aggregate photosynthesis and limitation diagnostics |
| Conductance | `C_STOMATA`, `C_LBLAYER` | Stomatal and leaf-boundary conductance diagnostics |
| Energy/water fluxes | `FCTR`, `EFLX_LH_TOT`, `FSH`, `FCEV`, `FGEV` | Transpiration, latent heat, sensible heat, and evaporation |
| Leaf/soil state | `TV`, `TG`, `TLAI`, `BTRAN`, `TSOI`, `H2OSOI`, `SOILLIQ`, `SOILICE`, `SOILPSI` | State used by canopy and hydrology tests |
| Ecosystem carbon | `NPP`, `AR`, `HR`, `AGB`, `ED_biomass`, `ED_balive`, `ED_bleaf`, `ED_bsapwood`, `ED_bstore` | Aggregate carbon-cycle checks |
| Demography | `ED_NCOHORTS`, `ED_NPATCHES`, `MORTALITY`, `RECRUITMENT`, `PATCH_AREA_BY_AGE`, `BIOMASS_BY_AGE`, `AGB_SCLS` | Later dynamic-vegetation validation |

This history file is not a suitable exact target for the current scalar leaf
port. Its values are monthly, spatially aggregated canopy outputs, while the
leaf solver consumes sub-timestep leaf-layer inputs. It will become useful
after radiation, cohort aggregation, canopy iteration, and temporal
accumulation have been ported.

## Observations

The observation files are headerless, one-value-per-line text files. They do
not contain timestamps, units, missing-value conventions, processing methods,
or uncertainty estimates. Their filenames and lengths imply the following
layouts:

| Product | Count | Likely layout | Missing values found |
| --- | ---: | --- | ---: |
| GPP, LE, SH, SM hourly | 35,040 each | 4 no-leap years × 8,760 hours | SM has 11 `nan`; others 0 |
| GPP, LE, SH, SM daily | 1,460 each | 4 × 365 days | 0 |
| Runoff daily | 365 | One year or a 365-day climatology; ambiguous | 0 |
| GPP, LE, SH, SM, Runoff seasonal mean | 12 each | Likely a monthly climatological cycle; “seasonal” is not defined | 0 |
| TreeSize seasonal mean | 36 | Structure is undocumented | 12 `nan` |

Likely history-variable matches are GPP → `GPP`, LE → `EFLX_LH_TOT`, SH →
`FSH`, runoff → `QRUNOFF`, and soil moisture → an aggregation of `H2OSOI`.
These mappings and units must be confirmed from the observation-generation
code or accompanying metadata. In particular, soil moisture needs a defined
depth weighting, and the tree-size vector needs labels for its 36 positions.

Use observations for calibration losses and held-out scientific evaluation.
Do not use them for bitwise or tight-tolerance implementation regression: they
include measurement error and processing choices, and they are independent of
the reference model run.

## What is necessary for each test

| Test | Required from this folder | Still required elsewhere |
| --- | --- | --- |
| Scalar leaf equations | None; use compact explicit fixtures | Generated local-source leaf fixtures (available); historical leaf captures unavailable |
| Leaf test using site meteorology | Selected forcing records | Conversion from `FSDS` to absorbed PAR and from wind to boundary conductance; fixed leaf state/parameters |
| Forcing reader | At least one forcing file; use several month lengths for calendar tests | Reader implementation and explicit time convention |
| Surface/static reader | Domain and surface files | Mapping into the standalone static-state schema |
| Short canopy trajectory | Forcing, surface/domain subset, selected expected history diagnostics | Initial canopy/soil state and submonthly reference output |
| Full 2003–2016 site run | All forcing and static inputs | Reconstructed cold-start state, FATES parameters and explicit configuration; nine-cycle protocol confirmed |
| 1,000-member ensemble replay | Parameter table, history output, and 2022 paper | Resolution of columns 21/24, author-side root-pair labels, and confirmed row-to-`sfc` mapping |
| Calibration/evaluation | Observations plus forcing | Units, timestamps, aggregation definitions, uncertainty/masks |
| Demographic validation | History file and FATES mapping variables | Initial cohort/patch state and complete dynamics configuration |

For the leaf port, the necessary future reference fixture should capture the
inputs at `LeafLayerPhotosynthesis` or its JAX equivalent: absorbed PAR,
photosynthetic pathway, `vcmax`, `jmax`, `kp`, maintenance respiration,
`gs0/gs1/gs2`, leaf temperature, pressure, CO₂ and O₂ partial pressures,
canopy vapor pressure, leaf saturation vapor pressure, boundary conductance,
and solver tolerance. Expected outputs should include gross and net
assimilation, stomatal conductance, intracellular CO₂, carbon-isotope
discrimination, convergence status, and—if exact solver parity is desired—the
Fortran iteration count. The monthly history file cannot reconstruct these
internal values.

## Recommended validation order

1. Keep the generated scalar Fortran fixtures in `gpu_ctsm/fixtures/` as the
   fast unit-test baseline; extend local-source cases as the port grows.
2. Test forcing and static-data readers with small slices from this folder.
3. Generate sub-timestep canopy fixtures from the pinned local source before
   comparing monthly history; historical boundary captures are unavailable.
4. Validate one member and one year, then expand to the full forcing period.
5. Preserve the recovered parameter schema, resolve the `fmax`/`slope` pair,
   and confirm member ordering before using all 1,000 members.
6. Use observations after forward regression passes, with separate scientific
   tolerances and documented aggregation.

Open the 2.6 GB history lazily and slice `time`, `sfc`, and `lndgrid` before
loading values. `ncdump -h` is sufficient for schema inspection. Avoid loading
the entire ensemble into memory for leaf or single-member tests.

## Provenance and integrity

Representative SHA-256 checksums from this copy are:

| File | SHA-256 |
| --- | --- |
| History output | `ec2186ae7b39f93bda3b7dd8ccaa12af0c87bcfdc1b1127be1adec46ff461f6c` |
| Domain | `030f1b3e3d0bb72ee0f061e758f7afd4baecfbe22a8b0e3cf13afded46096f6d` |
| Surface data | `b14a0692a18497a7e4000213f8191cab653e0fb1a7e95fd46dce905f2d5cbef0` |
| Parameter table | `e118f01d81ab0b4d1673b2097053b333c81ee200664e8f49f0081fd66fd8ba56` |
| Parameter table with corrected header | `72a458c680797b2a79c657e65e1e2e45b4389eb2f6933e4dbe8bbbb2358d16e9` |
| 2022 JAMES paper | `16711bf328831da2c9ecd5d8d0160ce32c6399a3a2561c2691d9857df24f43ce` |
| 2023 WRR paper | `b1d04019b2456b4b1e7e38215b7bc8353a7e942e129598a5125fef62e3eababf` |
| 2024 JAMES paper | `9af1aea8093f6b698d9563aca19d0bed7c83fb29354992647ded384c76a725ff` |
| First forcing month | `96adbb89536959ef859d4b84df437ee610f63d7c202bd670bc73b7b2e9e2d2e4` |
| Last forcing month | `29cbbc07780ac6d9e38e823c6eb1565de7d3f9f21e5e9de9c9bc65b6aa2ac231` |

The entire `data/reference/` folder is intentionally ignored by Git. Keep this
document and a future machine-readable manifest in version control; keep the
large model data local or in a versioned external data store.
