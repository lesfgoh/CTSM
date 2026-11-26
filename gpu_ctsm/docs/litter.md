# Living-tissue litter, fragmentation and the soil carbon boundary

`state/litter.py:FragmentingLitter` stores carbon per square metre of patch
ground in four above/below-ground CWD fuel classes and three leaf/root
chemical classes (labile, cellulose, lignin). Below-ground pools carry the
physical soil-layer axis. Seed/germinating-seed banks are separate unfinished
state, and are not represented by these four arrays.
`cold_fragmenting_litter` constructs the zero pools used by pinned
`EDInitMod` for non-SP cold starts. It does not initialize the separate seed
bank, cohort pools, soil BGC state or restart configuration.

`biogeochem/litter.py:tissue_litter_input` ports the living-tissue branch of
`EDPhysiologyMod:CWDInput`. Inputs are already removed organ losses in
kgC/individual/day, cohort density in individuals/patch m2, source DBH and
root profiles, and explicitly mapped chemical/fuel/allometry parameters.

- Leaf and reproductive losses and the litter-return fraction of herbivory
  use leaf chemistry. The grazed atmospheric remainder stays outside litter.
- Fine-root and storage losses use root chemistry and the full source root
  profile, including the top layer. The phenology scratch profile is unsuitable.
- Woody sapwood/structural losses enter CWD, split by above-ground allometric
  fraction and roots. Grass stem losses join surface leaf litter.
- Fuel fractions follow `FatesLitterMod:adjust_SF_CWD_frac`. Its 7.6 and .6
  parameters originate as default-real Fortran literals: their actual r8
  thresholds are 7.599999904632568 and .6000000238418579. Boundary fixtures
  preserve these values rather than replacing them with nominal decimals.

`fragment_litter` uses the source default HLM temperature/moisture scalar
product clipped to [0,1], then `CWDOut` and the non-seed part of
`PreDisturbanceIntegrateLitter`. Annual rates use 1/365, and above-ground
material uses the first soil-layer scalar. Only effective below-ground
layers fragment. Exports draw on **old** pools; today's new tissue losses
enter afterward. Invalid negative-pool proposals are rejected, not repaired
by capping their exports. The independent journal is new pools + exported
fragments - old pools - incoming tissue carbon.

`driver/soil_bgc_flux.py:soil_litter_boundary` ports the selected carbon
`FatesSoilBGCFluxMod:FluxIntoLitterPools` boundary. It accepts an explicit
patch axis and patch area fractions, distributes surface fragments by
normalized exp(-10*z_mid)*dz, maps below-ground fragments with a zero-based
soil/decomposition map, and retains labile/cellulose/lignin classes. Wood
uses the source cellulose/lignin fractions. It converts kgC/site-m2/day to
gC/soil-m3/s only after area/depth mapping. Optional daily imports are explicit
site-area mass receipts. Unmapped or inactive-layer mass invalidates the
proposal rather than disappearing. This boundary does not advance soil
decomposition, generate respiration or implement MIMICS quality diagnostics.

`examples/environmental_day.py` accepts `EnvironmentalLitterParameters` and
an initialized litter/held-flux checkpoint. It routes the carbon stage's full
phenological/maintenance export and separate grazed return, using the
post-growth DBH. It retains the new pools and the next day's soil flux with
physical/site/cohort/clock state. A second independent plant + fragmenting
litter + soil-export journal includes pending allocation and grazed
atmospheric carbon. Failed daily proposals restore every checkpoint field.
HLM decomposition scalars and chemical/fuel parameters remain explicit inputs;
the example does not invent them from root stress or canopy temperature.
Its allocation callbacks use shared woody allometry; the pure routing kernel
also supports mixed woody/grass cohorts. Root profiles must match the
configured rooting-depth bound.

Validation: 15 compiled source living-tissue/fragmentation/integration cases
and six compiled soil-boundary cases, including actual DBH boundaries,
grass routing, fresh-litter delay, layer limits, patch weighting, single-layer
decomposition and remapping. **27 litter/soil component checks pass**, including
mass journals, conditional gradients versus finite differences, batching,
inactive NaN padding and invalid-input rejection. The extracted procedures/
blocks, revision, compiler and source hashes are recorded by
`tools/generate_litter_fixture.py` and `tools/generate_soil_litter_fixture.py`.
The broader carbon/phenology/growth/checkpoint selection passes **230 tests**
on CPU FP64 (69.04 seconds). A litter-enabled 48-record day passes
(172.21 seconds), including persistent/held-flux state, post-dynamics optics,
plant/litter/soil-export conservation and whole-checkpoint rollback on invalid
calendar or excessive fragmentation. The extended full-day check also passes
(1278.33 seconds), including AD versus finite differences of final weighted
leaf plus persistent litter carbon with respect to Vcmax. This differentiates
through accepted physical intervals, site histories, cohort decisions,
allocation and litter routing on fixed active branches. These timings include
compilation/validation and are not throughput benchmarks. A process sample
confirmed substantial XLA CPU code-generation work during the long check.

Remaining: source parameter-file mapping and HLM decomposition scalars,
actual CTSM soil carbon pool updates/decomposition, root exudation production,
seed decay/germination/recruitment, natural/logging/fire mortality and cross-patch
disturbance receipts, nutrients and full site initialization/replay. Persisting
this carbon boundary does not establish a closed historical ecosystem model.
