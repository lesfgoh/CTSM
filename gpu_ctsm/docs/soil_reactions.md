# Soil reaction sources before concurrent transport

`driver/soil_reactions.py:soil_reaction_sources` assembles selected vertical
CENTURY, FATES C12, non-FUN, split-mineral-N reactions. Shared-column C/N
concentrations use `state/soil_biogeochemistry.py:SoilBiogeochemistryState`,
separate from soil heat/water stores and patch/cohort vegetation state.
Forcings carry the held FATES chemical C/N boundary in g/m3/s, explicit
layer mineral imports, physical fields, actual source node depths and the
upstream methane oxygen quantities. Do not infer source node depths from
layer thickness or infer plant litter N from carbon-only plant losses.

The pipeline follows `CNDriverMod`:

1. Prepare environmental scalars, texture/path coefficients and per-pool rates.
2. Calculate potential carbon loss and nitrogen demand from old stocks.
3. Sum potential HR serially and calculate nitrification/denitrification.
4. Resolve NH4/NO3 competition, with zero plant demand for FATES C12.
5. Calculate actual C/N transfers and reaction source increments, retaining
   respiration, N gases, uptake and supplemental imports in journals.

Fresh litter and newly imported mineral N are not available to the same
step's potential/competition calculations. They enter source updates afterward.
Gas potentials use potential HR, not the N-limited actual respiration.
Supplemental nitrogen is an explicit required policy argument; pinned C12
defaults map to ALL, and its mass import is retained. Recycling forcing nine
times does not select accelerated soil spinup: the rate multiplier remains
the ordinary source value unless a separate acceleration mode is configured.

By default the assembler follows `controlMod`'s anoxia=use_lch4 rule. Thus
methane-enabled calls also require the upstream decomposition oxygen-stress
field, distinct from the oxygen consumption/concentration used by gas
potentials. The two oxygen pathways must not be replaced by one another.
Explicit anoxia overrides are diagnostic configurations, not the default
reconstruction. Methane-off disables both source anoxia pathways.

Returned `flux_valid` certifies the source increments and upstream flux
journals, not a full soil checkpoint. Carbon and organic-N increments still
need `SoilBiogeochemLittVertTranspMod`'s concurrent transport. The
`state_after_reactions` candidate and `reaction_valid` support zero-transport
diagnostics; they must not replace the selected transport/state transaction.
Final positivity, leaching, precision control, transport boundary exports
and whole-step conservation must be checked before host commit.

Six connected tests pass on CPU FP64 (6.17 seconds): limited/supplemented
reaction pipelines, depth-weighted C/N journals, potential-before-actual
ordering, deferred fresh inputs, temperature-to-C/N/gas pipeline AD versus
finite differences and the analytic Q10 slope, independent-column batching,
invalid upstream oxygen and methane-off control behavior. Component formulas
have separate compiled Fortran fixtures; these assembled checks do not
constitute a full coupled soil transport run or historical replay.

Concurrent organic C/N transport is now connected in the intermediate
[reaction–transport stage](organic_transport.md). Default nitrate leaching and
precision control now follow it in the [soil checkpoint stage](soil_biogeochemistry.md).
Strictly sub-threshold mineral roundoff now reaches source leaching/precision
inside the full selected checkpoint, while standalone stages remain strict.
Next complete optional fast nitrate movement where selected, actual cold
pools/parameters and methane/O2 evolution.
Then audit the physical-record/midnight call and hold order and commit all
physical, soil, vegetation, gas and boundary state together. Historical
spinup/evaluation and long-run gradients remain unfinished.
