# Source record order and daily phase

Intentional implementation changes and unresolved port/source differences are
tracked in [implementation_decisions.md](implementation_decisions.md). The
phase-related findings below are summarized there as PHASE-001 through
THERMAL-001.

The pinned selected FATES soil-BGC/methane call chain is:

1. CanopyFluxes calls wrap_accumulatefluxes and AccumulateFluxes_ED: current canopy GPP/MR/fixation enters cohort buffers.
2. HydrologyNoDrainage/snow and EcosystemDynamicsPreDrainage: soil uses previously held litter and methane oxygen diagnostics.
3. HydrologyDrainage and EcosystemDynamicsPostDrainage/leaching.
4. WrapUpdateFatesRmean and high-frequency diagnostics.
5. FATES dynamics if is_beg_curr_day(): ecosystem dynamics, site update, HLM boundary publication and daily accumulator consumption/reset.
6. Methane uses current soil HR/potential nitrification and newly published FATES respiration/NPP on that dynamics call.
7. Later clm_fates%UpdateAccVars updates fire data, NOT cohort GPP/MR.

This corrects an earlier incomplete audit that inferred carbon accumulation from the name UpdateAccVars. A regression follows the actual canopy/wrapper/accumulator call chain and checks the late routine's fire-only implementation.

The daily gate tests current step-end TOD == source dtime, not TOD == 0. It includes the current first step's canopy fluxes. Steady 24-hour windows therefore end at that first-step timestamp. Use the source timestep, never an adaptive substep or forcing-recycle index. The gate matches seven compiled original cases.

The new driver/source_carbon_phase.py accumulates accepted current-record totals, exposes the actual window to daily dynamics, and proposes a reset only on the source gate. Cold accumulators start at zero elapsed: the first window can be partial, includes real current fluxes and is not rescaled to an invented full day. Later windows require 86400 seconds. Failed records/dynamics restore the phase and buffer; duplicates and skipped timestamps are rejected. Fixed integer source dt must divide a day and be shorter than a day. Restart users must restore the entire phase state.

The environmental-day example still uses prototype midnight grouping and does not yet consume this phase state. Wire its actual daily dynamics callback, physical/soil/gas/optics transaction and buffer reset into this schedule. Keep old litter for soil but new daily respiration/NPP for methane in the same source record. Original heat-order parity, full initialization, demographics and historical replay remain unfinished.

The source-phase adapter now feeds the actual carbon-day turnover/allocation
stage using the validated window length. This changes coverage validation,
not flux normalization or once-per-dynamics turnover. The resulting budget
can publish respiration holds through the existing receipt without fabricating
an elapsed day. On 2026-11-10, 37 phase/NPP/phenology checks passed in 16.18
seconds, including this cold partial stage and its hold proposal. Ten earlier
phase/gate/accepted-carbon checks passed in 2.57 seconds. The full host still
needs to combine these with its site summaries, BGC and optical checkpoint.

## Production replay ordering audit

The checked-in `src/main/clm_driver.F90` calls ecosystem dynamics before
drainage, then drainage, FATES dynamics, methane, and the following record's
canopy radiation and surface albedo.

The Python replay computes both drainage snapshots in its physical
integration. CENTURY uses the pre-drainage snapshot and previous accepted
methane oxygen. Leaching uses post-drainage water. Updated FATES root
respiration, patch NPP and root anatomy enter methane after dynamics, and
next-record optics follows methane. A failed late optical update rolls back
soil, methane, plant state and clock together.

The CPU FP64 production replay accepted records 16,177 and 16,178 with
the revised ordering. It restarted from the preserved-shortwave December
checkpoint with archive groundwater, TOPMODEL and reconstructed longwave.
The saved cursor and all 305 leaf checksums were verified in
`order-smoke.e4e4dx/` under the local Panama replay output directory.

The production runner subsequently moved the CENTURY reaction and organic
transport proposal ahead of FATES dynamics. Physical integration still
provides both drainage snapshots together. The reaction consumes the
pre-drainage snapshot, leaching consumes the post-drainage snapshot, and
methane consumes the post-dynamics patch exports. The two-record smoke
above predates this CENTURY scheduling change.
Repeating the same two records with the early CENTURY proposal accepted
through cursor 16,178. The output configuration and all 305 leaf hashes
matched the earlier run exactly (`century-order.oFlwTw/compare.py`).
This is a same-input replay comparison for that window.

The follow-up CPU FP64 pytest selection passed all 35 checkpoint,
radiation-clock, decomposition-wiring and Panama history cases in 37.53 s.
The JUnit report is `century-order.oFlwTw/focused.xml`.
The decomposition scalar, nitrate leaching and organic transport selections
also passed all 61 CPU FP64 cases in 12.66 s, including component reference
fixtures. See `century-order.oFlwTw/soil-reference.xml`. A matched complete
host record would still require reference snapshots and fluxes on both sides
of drainage and the FATES daily update.

The runner now finishes post-drainage leaching before FATES dynamics, as
`CNVegetationFacade.F90` calls `CNDriverLeaching` in the host's
post-drainage stage. Methane consumes that soil receipt after FATES.
All 21 source-runner, soil/gas boundary and coupled methane tests passed
on CPU FP64. Repeating the December production window with this move
accepted through cursor 16,178 with all 305 checkpoint leaves bit-for-bit
identical to the original scheduling baseline (`leaching-order.jQmQwo/`).

## Current radiation and soil heat

The CTSM driver evaluates `SurfaceRadiation` with held albedo before
`CanopyFluxes`. It then calls `SoilTemperature` with the current absorbed
shortwave and energy fluxes. The next `SurfaceAlbedo` call follows methane.
The Panama example also evaluates current shortwave with its held radiation
clock and verifies the ground shortwave receipt against the patch-area
aggregate. It passes that radiation into `evolving_land_step`, where
`fractional_land_step` solves canopy and ground exchange as part of the
coupled temperature proposal. A matched thermal comparison needs to trace
the current absorbed shortwave, canopy and ground sensible/latent fluxes,
soil layer temperatures, and storage changes across those stages.

The existing ground-budget and host heat-matrix fixtures cover the
component equations in that trace. Their thermal source hash matches the
checked-in `SoilTemperatureMod.F90`, and the ground-budget fixture also
matches `SurfaceRadiationMod.F90` and `BalanceCheckMod.F90`. All 11
selected CPU FP64 cases passed in 2.20 s. A matched full record still
requires a common state and native fluxes across the canopy-to-soil call.

Panama now publishes `FSH_V` and `FSH_G` from the accepted canopy and ground
exchange rates. The archive contains both terms on the same axes and with
the same W/m² units as `FSH`. Across 168,000 archived member-months,
`FSH - FSH_V - FSH_G` has an RMS residual of 1.28e-6 W/m² and a maximum
absolute residual of 1.44e-5 W/m². This supports comparing the split terms
alongside the total when a matched state is available.
The member-257 CPU FP64 cold-start diagnostic accepted 1,800 s and
reported −398.876012 W/m² total, −3.790940 from canopy and −395.085072
from ground. The two components closed to within 1e-10 W/m²
(`sensible-heat.WFjKaA/`). These are initial transient fluxes.
The saved first-record profile exposes a specific thermal parity case:
the natural-column initializer sets 272 K and assigns initial water to
ice, while the accepted member-257 checkpoint has zero ice throughout
the ten hydrologic layers and temperatures from 221.95 to 246.95 K there.
The energy and sensible-heat closure checks alone therefore cannot certify
phase parity. Compare native and port liquid/ice, temperature and enthalpy
from the same 272 K start to locate where this transition first differs.

The port's equilibrium inversion can reproduce the direction of this
transition without forcing. For 30 kg/m² initially all ice at 272 K,
150,000 J/(m² K) dry heat capacity, 0.4 porosity, a 0.1 m layer,
1,000 mm suction and exponent 8, the FP64 inversion produces 14.787669
kg/m² liquid at 251.931829 K with a −1.31e-8 J/m² enthalpy residual.
CTSM's `SoilTemperatureMod.F90` enables normal-ice melting only when the
temperature proposal exceeds freezing. The supercooled-water calculation
limits freezing of existing liquid and does not enable melting below
freezing. A source-ordered thermal path must retain the old phase masses
through the sensible-temperature proposal, then apply these phase gates.

The snow-free source heat wrapper now reports physical enthalpy storage
separately from the native frozen-coefficient heat receipts. In the
four-layer 272 K diagnostic, a 100 W/m² surface input gives negligible
physical residual while the melting layer stays at freezing. A 3,000 W/m²
stress case melts the top layer completely and leaves a 64.43 W/m²
physical residual from its changed heat capacity. A production path must
account for that discrepancy before it can pass the existing energy gate.

Panama's opt-in `--source-ordered-soil` path preserves the source phase
transfer and spends the remaining sensible heat using the updated heat
capacity. It keeps the native and physical budgets separate in the column
solver and preserves ice through liquid drainage. The member-257 CPU FP64
production smoke accepted one record (`source-soil.3lyZEB/`). All saved
leaf checksums matched. Across ten hydrologic layers it retained 1,488.12
kg/m² of ice and 1.98 kg/m² of liquid, with temperatures of 272–273.15 K.
The equilibrium run from the same cold start retained zero ice and gave
221.95–246.95 K. This validates the new path on the pinned initial record.
Matched native host output and longer snow-free windows remain open.
