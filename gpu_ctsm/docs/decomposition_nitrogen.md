# CENTURY nitrogen demand, competition and reaction sources

`biogeochem/decomposition_nitrogen.py` prepares nitrogen fluxes for the
six-pool/eight-transfer FATES CENTURY cascade, without silently assuming
unlimited mineral nitrogen. Concentrations are gN/m3, rates gN/m3/s and
source increments gN/m3/timestep. Layer precedes the pool/transfer axis.

`potential_nitrogen_demand` follows `SoilBiogeochemPotentialMod`. Litter C:N
floats with its carbon/nitrogen stocks when N>0, while SOM uses the supplied
three fixed source C:N ratios. Nitrogen-free donors have zero donor-N ratio
in the mineral-demand expression. Empty litter's unused C:N payload is zero;
source leaves it undefined and does not read it. Positive demand denotes
immobilization, negative demand mineralization. Positive/negative totals are
accumulated serially in source transition order.

`nitrogen_competition` ports the initial ordinary single-mineral-N branch.
It preserves the strict demand*dt < available comparison: equality enters
the limited branch. Supplementary-N mode is explicit; it imports the
shortfall rather than concealing it in a changed limitation fraction.

`split_nitrogen_competition` ports the main per-layer CENTURY/non-FUN branch
of `SoilBiogeochemCompetitionMod`, including:

- Weighted plant/decomposer/nitrifier competition for NH4, with source caps.
- Subsequent NO3 competition for residual plant/decomposer demand and
  denitrification. Newly nitrified NO3 is unavailable in this competition step.
- Separate realized immobilization fractions and NH4/NO3 fluxes, plus N2O
  diagnostics. The active nitrification N2O loss fraction is **6e-4**;
  the nearby .02 value in `clm_varcon` is commented out.
- Source supplementary-N corrections to NH4, preserving the pre-correction
  limitation diagnostics and retaining the explicit import receipt.

The source defaults matter for reconstruction: pinned
`namelist_defaults_ctsm.xml` enables `use_nitrif_denitrif` for non-None soil
decomposition, defaults FUN off for FATES, and maps FATES carbon-only PARTEH
to **suplnitro=ALL**. Thus the reconstructed C12 driver must select split
competition with supplemental nitrogen. These are pinned CTSM defaults, not
proof of the unavailable historical ELM settings. The pure kernels expose
the flag separately; plant PARTEH mode alone does not set it inside a kernel.
FATES C12 plant demand is zero in the source. N-coupled/FUN uptake and later
column residual-uptake redistribution are not implemented by these per-layer
interfaces.

`state/soil_nitrogen.py:SoilNitrogenState` stores organic pools, NH4 and NO3.
`nitrogen_reaction_proposal` follows actual donor-N transfers in
`SoilBiogeochemDecompMod`, the two organic-source passes in
`SoilBiogeochemNStateUpdate1Mod`, then the non-FUN split-mineral update order.
It retains external organic/mineral inputs, uptake, supplemental imports and
gaseous loss. Total denitrification includes its N2O fraction; that diagnostic
must not be exported a second time. A full organic + NH4 + NO3 journal checks
the independently supplied inputs and outputs, with no pool clipping.

Source vectors and untransported candidates have distinct validity flags:
`flux_valid` certifies upstream state/fluxes, finite source increments and
their journals. `valid` additionally requires a nonnegative reaction-only
candidate. Carbon and organic-N source vectors must enter concurrent vertical
transport before committing the full soil state; a negative reaction-only
intermediate must not by itself reject a valid transported solution. Conversely,
a valid flux vector never authorizes committing a negative final candidate.
The N flux flag checks finite mineral candidates; final nonnegative checks
remain in `valid` and the standalone reaction–transport stage. Only the full
[soil checkpoint](soil_biogeochemistry.md) may defer strictly sub-threshold
mineral roundoff to source leaching/precision, with numerical-import receipts.

Compiled validation fixtures include 14 potential-N/single-mineral cases,
15 unmodified main split-competition cases and 10 actual-N/source-update
cases with supplied coherent receipts. Tests cover boundary equality,
floating/fixed C:N, empty donors, weighted caps, supplements, gas accounting,
independent mass journals, batching and AD versus finite differences through
potential N -> competition -> carbon and nitrogen candidates. Both limited
and supplemented modes are covered: with supplemental N, immobilization is
fully realized and organic-N sensitivity to mineral availability vanishes
on the tested fixed branches, while the external import remains explicit.
The generators/JSON fixtures record source hashes, CTSM revision, compiler
and exact reference scope. They do not establish a closed soil model.
The combined carbon/phenology/growth/litter/soil-boundary/decomposition/N
selection passes **310 CPU FP64 tests** (70.26 seconds). This is a focused
component regression selection, not a full-suite or historical replay run.

Potential nitrification/denitrification and N2/N2O ratios are now ported in
[nitrification.md](nitrification.md), and [soil_reactions.md](soil_reactions.md)
assembles the selected C12 reaction sequence with explicit methane fields.
Remaining: methane/O2 production and evolution, source deposition/fixation
and transport/leaching, precision control, actual
parameter/cold-state mapping, and the concurrent soil transaction integrated
with host physical records. FUN/MIMICS and N-coupled vegetation require their
own selected branches. Full historical replay remains unfinished.
