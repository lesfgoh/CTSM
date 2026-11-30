# Additional implementation choices for review

This is a partial inventory of settings, source-aligned branches and observed
differences identified during the broader code audit. The audit did not
establish who made every choice. Some entries may overlap work from this chat.
Coverage is limited to the areas inspected. A complete inventory would require
a systematic comparison across source routines, port callers and supported
configurations.

| ID | Item reviewed | Evidence |
| --- | --- | --- |
| ARCH-002 | The plan assigns bounded FP64 validation to the MacBook and long runs and accelerator scaling to the cluster. The replay CLI enables FP64 explicitly. | [Plan](implementation_plan.md), [replay](../examples/panama_replay.py) |
| ARCH-003 | Fixed cohort and patch capacities with active/new masks replace dynamic allocation. Overflow can reject the transaction. | [Cohort lifecycle](cohort_lifecycle.md), [patch dynamics](patch_dynamics.md) |
| AD-001 | Leaf CO₂ uses 54 bisection steps and implicit differentiation, with C3, Ball–Berry, net assimilation and FvCB defaults. Native iteration and fallback paths differ. | [Leaf solver](../src/gpu_ctsm/biogeophys/photosynthesis.py) |
| AD-002 | The canopy uses a coupled implicit root derivative and bounded Newton proposals. Generic temperature bounds are 230–340 K. | [Canopy solver](../src/gpu_ctsm/biogeophys/canopy_energy.py) |
| AD-003 | Adaptive integration detaches trials and recomputes accepted physics for differentiation. Gradients are conditional on the accepted grid and branches. Generic limits are a 1 s floor and 64 attempts. | [Interval controller](../src/gpu_ctsm/driver/evolving_interval.py) |
| AD-004 | Forward Panama replay uses `differentiate=False` for the physical advance. | [Replay binding](../examples/source_environmental_record.py) |
| CLOCK-001 | The CLI uses LILAC. Lower-level NUOPC support needs explicit atmospheric calendar inputs. The land clock advances across forcing cycles. | [Calendar adapter](../src/gpu_ctsm/driver/cheng_records.py), [replay](../examples/panama_replay.py) |
| FORCE-001 | The circular orbit approximates native solar geometry. A supplied-declination option also exists. | [Forcing adapter](../src/gpu_ctsm/driver/forcing.py) |
| FORCE-002 | Hourly flux means are held over subintervals to preserve their integrals. Selected states support hold or linear interpolation. | [Forcing I/O](../src/gpu_ctsm/io/forcing.py) |
| FORCE-003 | Fixed and CLM4 offline shortwave partitions are available. Nighttime policies can preserve, discard or reject positive incident shortwave. | [Forcing adapter](../src/gpu_ctsm/driver/forcing.py) |
| FORCE-004 | Longwave may be a configured constant or supplied on the resampled timestamps. Supplied data identity enters restart configuration. | [Forcing notes](surface_and_forcing.md), [replay](../examples/panama_replay.py) |
| PARAM-001 | Parameter rows are selected positionally and hashed for restart. The history member is explicit and separate. | [Replay](../examples/panama_replay.py) |
| PARAM-002 | Panama provisionally maps ten layers to paired groups 1–5 and applies early/late member overrides to the same tropical evergreen source PFT. The fmax column defaults to 21. | [Member binding](../src/gpu_ctsm/driver/cheng_parameters.py), [replay](../examples/panama_replay.py) |
| INIT-002 | Panama uses 15 thermal nodes and ten hydrologic and decomposition layers. Member porosity enters the thermal mixture before calculation. The organic fraction is unsquared. | [Soil grid](../src/gpu_ctsm/driver/cheng_soil_grid.py), [replay](../examples/panama_replay.py) |
| INIT-003 | Reconstructed stocks use minimum-height cohorts, fully flushed evergreen phenology and selected six-pool CENTURY defaults. Replay uses one leaf-age slot and three uptake-memory layers. | [Cold start](../src/gpu_ctsm/driver/cheng_cold_start.py), [replay](../examples/panama_replay.py) |
| INIT-004 | Native treefall defaults to a 10,000 m² site and three patch slots. Disabling treefall defaults to 1 m² and one slot. Replay also sets cohort, canopy and fusion limits. | [Replay settings](../examples/panama_replay.py) |
| THERMAL-002 | The linear heat kernel defaults to physical layer heat capacity and exposes optional first-layer `surface_capr` tuning. | [Thermal solver](../src/gpu_ctsm/biogeophys/soil_thermal.py) |
| PHYS-001 | Bounded adaptive substeps retry invalid proposals and detected events. The physical example uses a 900 s cap and a 30 s floor. | [Interval design](evolving_intervals.md), [physical caller](../examples/vegetated_land.py) |
| PHYS-002 | Panama widens the canopy search domain to 230–350 K following the hot-root rejection at record 20,195. | [Plan](implementation_plan.md), [replay](../examples/panama_replay.py) |
| HYDRO-001 | Panama defaults to non-aquifer lateral and perched drainage. Archive groundwater and TOPMODEL surface runoff are opt-in. | [Replay](../examples/panama_replay.py) |
| ORDER-002 | Production replay stages soil reactions and leaching before FATES, methane after FATES, and next optics after methane. The physical integrator computes both drainage snapshots together. | [Source-order audit](source_record_order.md) |
| BIO-001 | The selected path uses C12 and vertical CENTURY with split mineral N, non-FUN reactions, N supplementation in Panama, and fast aqueous nitrate movement off. | [Soil stage](soil_biogeochemistry.md), [replay binding](../examples/source_environmental_record.py) |
| BIO-002 | Methane root respiration uses held daily maintenance and growth respiration. Patch NPP uses signed current allocation. | [FATES gas boundary](fates_gas_boundary.md) |
| BIO-003 | Litter scalars use accepted pre-drainage state and source-derived functions. Provisional fragmentation rates are 0.52, 0.383, 0.383 and 0.19 per year for wood and 1 per year for fine litter. | [Replay](../examples/panama_replay.py) |
| BIO-004 | Panama enables native treefall by default and supplies zero external seed import, dispersal fractions, other disturbance and land-use rates. | [Replay](../examples/panama_replay.py) |
| BIO-005 | Provisional methane inputs include ground conductance 0.005, microtopographic sigma 0.05 and zero surface fraction and active-layer inputs. | [Replay](../examples/panama_replay.py), [methane inputs](../src/gpu_ctsm/driver/cheng_soil_methane.py) |
| PREC-001 | Selected native C/N rounding and truncation rules are retained. Numerical additions and truncation sinks have explicit receipts. Stocks outside allowed roundoff are rejected. | [Soil precision notes](soil_biogeochemistry.md) |
| ACCEPT-002 | Panama requires absolute residuals strictly below 1e-7 mm water, 1e-4 W/m² energy, 1e-8 gC/m² carbon and 1e-9 gN/m² nitrogen. | [Replay](../examples/panama_replay.py) |
| IO-001 | Versioned checkpoints verify configuration. Legacy files missing a member-row hash can load with a warning. Spin-up templates ignore monthly-unit inventory. | [Checkpoint loader](../examples/panama_replay.py) |
| HIST-001 | Monthly comparison uses an explicit history member, accepted integrals and area weighting. Unsupported archive fields are reported as unmatched. | [Replay history](../examples/panama_replay.py), [monthly accumulator](../src/gpu_ctsm/driver/monthly.py) |
| INIT-001 | The natural-soil reconstruction uses the pinned native 272 K fallback and assigns initial water to ice at or below freezing. The original Panama configuration is unknown. | [Cold soil initialization](../src/gpu_ctsm/driver/cheng_cold_soil.py) |
| PHASE-003 | The source-ordered option has separate checkpoint identity. Long default-path replay evidence and the bounded opt-in smoke cover distinct configurations. | [Replay](../examples/panama_replay.py), [source-order audit](source_record_order.md) |
| ORDER-001 | The current canopy step enters the source daily carbon window before the first-step FATES gate. The cold gate uses its actual partial window. | [Source-order audit](source_record_order.md), [carbon phase](../src/gpu_ctsm/driver/source_carbon_phase.py) |
| ORDER-003 | Soil reads the prior accepted litter export. Methane reads newly published respiration and patch NPP on the daily gate. | [Source-order audit](source_record_order.md), [record runner](../src/gpu_ctsm/driver/source_record_runner.py) |
