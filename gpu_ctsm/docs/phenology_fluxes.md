# Phenological carbon drop and storage flush

`biogeochem/phenology_fluxes.py` ports the carbon12 statements in
`PRTLossFluxesMod:PRTPhenologyFlush` and
`DeciduousTurnoverSimpleRetranslocation`. It supports one storage pool,
physical leaf-age bins and scalar fine-root/sapwood/structural pools.
Leaf/root operations support woody plants; stem operations require a
non-woody PFT. These are the selected organs used by source phenology.

Carbon drop has zero retranslocation: each selected pool loses the supplied
fraction into its turnover/litter receipt. Flush transfers a fraction of
current storage into the youngest leaf bin or selected scalar organ.
Its signed net-allocation receipt conserves carbon internally; this is not
new GPP. No storage capacity, fraction clipping or inferred event schedule
is added. Invalid fractions/negative pools produce invalid proposals.

`PhenologyInputs` holds ordered `PhenologyEvent(action,organ,fraction)`
operations, per-event call gates and a woody selector. Close over static strings/event structure
when JITing. Fractions may vary across cohorts. Sequential flushes use
remaining storage; drop-then-flush and flush-then-drop are distinct. Invalid
intermediate proposals cannot be repaired by later operations. Inactive
payloads are sanitized before arithmetic. Disabling an operation holds active
cohort pools; it does not turn that cohort into zero padding. This permits
grass-only stem operations in mixed woody/non-woody batches.

`carbon_day_stage(...,phenology=...)` follows `EDMainMod` ordering: prescribed
phenology, daily budget, grazing, maintenance turnover, aging and allocation.
The budget sees post-flush storage. Phenological and maintenance turnover
join for phase-one leaf/root replacement. `stage.total_litter` is their
aggregate receipt; **use it for the full daily carbon journal**.
`stage.turnover.litter` remains maintenance-only. Grazed litter/atmospheric
return stays in `.herbivory` and is excluded from replacement turnover.

`advance_clocked_day` accepts these operations and explicit deciduous,
hydraulic-dormancy, drought and canopy-layer flags. Its full-day journal
uses total litter and separate consumed herbivory. Only committed daily
audits may export receipts; failed-stage values remain proposals.

`tools/generate_phenology_flux_fixture.py` compiles extracted source pool and
additive turnover/net-allocation statements. The 21 cases include all four
organs, zero/partial/full loss, sequential storage, operation order and
unclipped excessive loss. The fixture records source hash, FATES revision
and compiler. Together with batching/AD/ordering/conservation checks and
existing grazing/vegetation/growth regressions, **110 tests pass** on CPU
FP64 (33.96 seconds), including the mixed-PFT call-gate check.
The coupled 48-record prescribed-phenology day also passes (144.31 seconds):
leaf/root drop, storage flush, deciduous maintenance selection and all
allocation phases preserve combined litter and close independent daily
carbon/water/heat journals. This does not validate environmental decisions.

This is flux bookkeeping with prescribed decisions. The environmental
`phenology` transitions, source cumulative histories,
dates and site cold defaults are available in [site_phenology.md](site_phenology.md);
source running summaries and the single-patch atomic daily host are described
in [running_summary.md](running_summary.md).
Cohort leaf-status, elongation/target feedback and the
`phenology_leafonoff` decisions/deficits are now available in
[cohort_phenology.md](cohort_phenology.md). Satellite
phenology, nutrients, soil decomposition and seed/mortality litter sources remain required
where selected. These kernels do not constitute a complete seasonal cycle
or establish historical initialization/replay parity.
Living-tissue exports can now enter persistent chemical/fuel litter pools
and the soil boundary; see [litter.md](litter.md).
