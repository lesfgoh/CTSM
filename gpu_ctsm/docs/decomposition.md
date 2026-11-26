# FATES CENTURY carbon cascade proposals

`biogeochem/decomposition.py` ports the selected ordinary (non-matrix)
CENTURY/FATES carbon cascade. Six soil pools use trailing order metabolic,
cellulose and lignin litter, then active, slow and passive soil organic
matter. Eight transfers connect these pools. FATES owns CWD fragmentation,
so the soil cascade has no duplicate CWD pool or fragmentation transitions.

`century_cascade` constructs source texture-dependent active-SOM paths and
respiration fractions from sand percent, plus the explicit six respiration
parameters for the other transitions. Each donor's path fractions sum to
one. `century_rate_constants` combines source lifetimes in years, calendar
days/year and the separate temperature, moisture, depth and oxygen scalars
in source multiplication order. Cellulose and lignin share tau_l2_l3;
inconsistent values are rejected. Ordinary spinup_state=0 uses multiplier
one; a caller selecting acceleration must supply the actual source
geographical/pool multiplier, rather than interpreting forcing recycling
as accelerated soil spinup.

`fates_litter_pool_flux` maps the held FATES boundary from chemical/layer
axes to the first three pool slots in layer/pool order, with zero SOM inputs.
All carbon stocks are gC/m3, fluxes gC/m3/s, and increments gC/m3/timestep.

`carbon_cascade_proposal` composes these selected source operations:

1. Calculate potential carbon loss from old donor concentration, its rate
   and the transfer's path fraction. Empty or inactive donors contribute zero.
2. Limit only positive potential nitrogen-immobilizing transfers by the
   layer's fraction of potential immobilization (`fpi`). Both potential N
   demand and fpi are explicit same-step upstream inputs. They are not
   silently replaced by unlimited availability. Empty/inactive donors must
   have zero potential N demand.
3. Partition actual carbon loss into respiration and recipient transfer.
4. Initialize a source vector from incoming litter, then update it serially
   in the eight source transition orderings, following `CNCStateUpdate1Mod`.
5. Produce the source increment, a reaction-only carbon candidate, and an
   independent per-layer carbon journal. Fresh incoming litter does not
   decompose in the same step. Negative stocks invalidate the reaction-only candidate;
   respiration or transfer is never capped to repair an overdraw.

The **source increment**, rather than an independently committed reaction-only
state, must feed `SoilBiogeochemLittVertTranspMod`'s concurrent source/transport
solve. The candidate is valid for a zero-transport reference or diagnostics;
it is not a substitute for the selected full vertical-transport model.
The flux/source vector has separate `flux_valid` status, permitting a concurrent
transport solve even when the reaction-only candidate is negative. The full
solver must check its own transported stocks and journals before committing.
Potential-N demand, single/split competition, supplementation and selected
N reaction source updates are now ported; see
[decomposition_nitrogen.md](decomposition_nitrogen.md). Gas potentials are now
ported and joined to the reaction pipeline; see [soil_reactions.md](soil_reactions.md).
Transport/leaching and remaining mineral-N processes are open.

`tools/generate_decomposition_fixture.py` compiles the extracted texture,
path/rate, potential-carbon, selective actual-flux and carbon-source-vector
blocks with supplied upstream N demand and fpi. Twelve compiled cases cover
texture extremes, shared donor paths, limited/unlimited immobilization,
fresh litter with empty pools, inactive rates, day-length updates, explicit
acceleration and respiration limits. **16 CPU FP64 checks pass** (3.53 seconds),
including independent depth-weighted carbon journals, conditional moisture-to-
carbon AD versus finite differences, the full physical water-potential/scalar/
rate/carbon chain gradient, batching, invalid parameters, incoherent
N input and unrepaired overdraw. The fixture records the CTSM revision,
source hashes, compiler and explicit scope. It does not validate the upstream
N solver, vertical transport, historical parameter mapping or a full soil run.

Next complete the vertical-transport/state transaction, methane/O2 evolution,
remaining mineral-N processes and cold soil pools. Then establish
source call/hold timing before adding the soil model to accepted physical
records and the midnight FATES/soil boundary. These remain required for
historical cold start and the nine-cycle spinup.
