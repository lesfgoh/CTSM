# Source C12 reproduction and seed proposals

`demography.seeds` implements the selected default-regeneration C12 seed
boundary from pinned `PRTLossFluxesMod`, `EDPhysiologyMod` and
`FatesSoilBGCFluxMod`. All routines produce uncommitted proposals/receipts.

`release_reproduction` follows `PRTReproRelease`: released mass leaves the
reproductive pool without becoming turnover; the source bookkeeping reference
is remaining mass minus the unchanged allocation receipt. Full `SeedUpdate`
releases the entire pool, while the lower-level routine supports explicit
partial release. Storage on surviving plants is unchanged.

`site_seed_rain` uses pre-mortality cohort counts and the non-disturbance annual
count derivative. It sums reproductive release and the source
`allom_frbstor_repro` share of dying storage in cohort traversal order, with
explicit cohort/PFT mapping. That storage receipt is part of dying-plant
carbon, not another withdrawal from survivors. The population/litter/seed
transaction must account for it exactly once.

`distribute_seed_rain` retains source local mixing, optional dispersal export,
annual prescribed supplementation and imported neighboring seeds. In nocomp
mode, local rain is normalized over matching patch area and supplementation
is restricted to matching patches. Neighbor imports remain on all enabled
patch/PFT combinations, including a bare-labeled patch. Zero-based labels use
`-1` for the source bare label. The full patch-area inventory and an independent
site seed-input/output journal gate acceptance; unrepresented seed rain is
not silently discarded. TRS non-seed reproductive decay is outside this branch.

`default_seed_bank_step` computes viable and germinated decay from OLD stocks.
Potential germination uses OLD viable mass, the native 1 kgC/m2/year cap and
cold/drought phenology gates. The actual transfer is then capped by available
viable seed including current rain, as in `PreDisturbanceIntegrateLitter`.
Germinated stock is retained for a separate recruitment construction consumer.
Excessive rates or invalid stocks reject the complete proposed bank rather
than clipping a negative stock.

`seed_litter_boundary` routes viable/germinated decay immediately to the
soil boundary using PFT leaf chemistry and the authoritative surface profile.
Its daily mass is supplied once through the existing soil-litter
`daily_import` interface. Sending it through fragmenting leaf litter would
introduce a non-source delay.

Two fixture generators extract and compile original bodies and retain source
hashes/compiler provenance: `generate_seed_fixture.py` covers six release/
rain/distribution cases, and `generate_seed_bank_fixture.py` covers five
default stock/gate/direct-soil-export cases. Tests also verify mass journals,
conditional gradients, preservation of allocation bookkeeping, rejection of
invalid/unrepresented transfers and first-day rain not germinating from an
invented old stock.

On 2026-11-18, **32 seed/mortality/natural-death CPU FP64 tests passed in
4.32 seconds** (14 seed checks). The existing source vegetated-record/clock/
runner/mortality/initial-seed compatibility selection passed **44 tests in
176.97 seconds**, including initially empty and resolved snow representations;
that regression checks compatibility and does not revive deferred snow work.

## Required integration order

The source `ed_integrate_state_variables` computes mortality derivatives
before current allocation/turnover/age updates. After growth it calls
`SeedUpdate`, computes litter fluxes, integrates litter/seed pools, then
updates cohort counts. `ed_update_site` subsequently applies canopy/patch
organization and termination. A host must therefore retain the pre-growth
mortality snapshot rather than recomputing mortality from post-growth storage.

The current environmental runner still uses fixed cohort populations and does
not yet checkpoint/advance these seed banks. Remaining work includes actual
held PFT-stress/mortality inputs, native complete mortality-litter comparison,
one complete population/litter/seed checkpoint, recruitment construction,
patch disturbance and cohort operations. TRS seedlings, spatial dispersal
operators, CNP seed stoichiometry and logging-harvest exports are not supplied
by this selected C12/default-regeneration increment. Full cold initialization
and historical nine-cycle replay remain required.
