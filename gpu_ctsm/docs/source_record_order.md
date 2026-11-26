# Source record order and daily phase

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
