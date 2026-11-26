# Source grazing and carbon loss receipts

`biogeochem/herbivory.py:graze` ports the carbon12 leaf branch of
`FatesLandUseChangeMod:FatesGrazing` and
`PRTLossFluxesMod:PRTHerbivoryLosses`. `GrazingInputs` supplies explicit
land-use rate, PFT palatability, current height/treelai, source crown depth,
grazer reach, cropland/woody selectors and carbon use efficiency.
No site values are inferred. The host maps its land-use/PFT parameters;
the pinned `FatesConstantsMod` identifies cropland as label 5.

The actual source condition disables grazing whenever NPP is nonpositive,
including non-cropland land uses, despite the narrower nearby comment.
Cropland additionally requires LAI >= .25. Enabled woody grazing multiplies
the rate by the clipped fraction of crown below grazer reach. Crown depth
comes from the existing source allometry; disabled grazing does not consume
unused crown payloads. Rates are fractions per daily call, not per second.

Consumed carbon is removed from every leaf-age bin with no retranslocation.
The incremental by-age receipt remains separate from existing same-day
herbivory totals. `EDPhysiologyMod:CWDInput` sends the use-efficient
fraction to leaf fine litter and the remainder to atmospheric loss. The
kernel reports both per individual; cohort density, decomposition-class
partition and actual litter/soil stores remain downstream responsibilities.
No fraction is capped to conceal negative pool proposals: excessive loss is
returned with `valid=False` and must not be committed.

`carbon_day_stage(...,grazing=...)` follows the pinned `EDMainMod` order:
daily budget, grazing, maintenance turnover, leaf aging and staged allocation.
Herbivory is not added to maintenance turnover's leaf replacement flux.
Its carbon residual includes consumed biomass, and `.herbivory` retains
separate litter/atmospheric receipts. `advance_clocked_day` also accepts
`grazing` and includes consumption in its independent daily carbon journal.
Consume daily receipts only when the entire day commits.

`tools/generate_herbivory_fixture.py` compiles extracted source rate/gate,
woody crown-depth modes 1/2, additive loss and atmospheric split expressions.
`fixtures/herbivory_reference.json` records source hashes, FATES revision,
compiler and 13 controlled cases. Fifteen new checks cover those cases,
batch/inactive payloads, conditional gradients, ordering and daily conservation.
Together with the existing vegetation/growth allocation regressions,
**85 tests pass** on CPU FP64 (34.66 seconds).

This is carbon-only grazing bookkeeping. Prescribed carbon drop/flush is
now available in [phenology_fluxes.md](phenology_fluxes.md); environmental
phenology decisions are documented in [site_phenology.md](site_phenology.md).
Living-tissue/grazed-return chemical routing and persistent fragmenting pools
are now available in [litter.md](litter.md). Nutrient elements, parameter
mapping, soil decomposition, starvation/mortality,
demography and full historical initialization/replay remain required.

The coupled 48-record grazing-day check also passes (144.41 seconds, CPU
FP64). It uses source cohort crown geometry, real FATES physiology, source
snow/optical record commits and all allocation phases. Consumed carbon is
nonzero, litter/atmospheric receipts close the independent daily carbon
journal, physical land/clock state matches the ungrazed day, and the resulting
plant state changes. This is a synthetic prescribed-parameter branch check,
not a site grazing reconstruction, a grazing-day gradient check or soil-BGC
routing validation.
