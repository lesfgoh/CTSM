# CTSM–FATES agent run log

Record one entry per package attempt. Use the fields below for new entries.
Write `unavailable` for measurements the harness did not capture.

| Field | What to record |
| --- | --- |
| Run | Date, brief, exact model ID if available, harness, starting revision and candidate commit or diff reference |
| Outcome | Integrated, revised before integration, rejected or blocked. Include the error or review finding and any follow-up changes. |
| Verification | Agent and Codex checks separately, with command or log reference, exit status and test wall time |
| Cost | Harness estimate and provider-reported tokens if available. Record Codex review or rework separately when measured. |
| Next brief | One observed behavior and a concrete change to try, with a link to the workflow change if adopted |

Local log paths identify retained evidence on the machine that ran the agent.

## 2026-11-26

- **Panama record 11953.** Flash-1017 reproduced a mortality rejection from
  checkpoint 11952 and traced it to roundoff in the held water-stress mean.
  The patch keeps that mean within the fraction domain. Ten main-checkout
  patch-history tests passed, and a clean archive restart accepted record
  11953. Harness estimate $14.23. Evidence is under
  `/tmp/ctsm-11953-flash.0BLxXA`.

- **Archive evaluation fluxes.** Flash-1017 added monthly latent heat,
  sensible heat and total liquid runoff. Codex integrated the targeted
  changes and verified 20 focused tests, including checkpoint compatibility.
  The archive smoke restored spinup checkpoint 11952 and accepted records
  11953–11954 with all production gates enabled. Full evaluation is pending.
  Harness estimate $14.03. Evidence is under `/tmp/ctsm-eval-flash.MzGly5`.

- **Coupled benchmark.** Flash-1017 via Claude Code implemented the CLI in
  `/tmp/ctsm-coupled-bench.QomRiE` ($2.49 harness estimate). Codex verified
  matching model sources and example setup, ran one forward-only smoke and
  one three-repeat gradient benchmark, then integrated the script. The
  one-day CPU FP64 gradient run accepted 96 substeps and returned a finite,
  nonzero gradient. See `cpu-gradient.log` and `flash.jsonl` in that directory.

## 2026-11-24

- **Panama native treefall acceptance.** DeepSeek Flash (`deepseek-flash`,
  V4.1-Flash-1017) via Claude Code, starting at isolated revision
  `a4dfda76a`. It identified the duplicate primary-patch and next-spawn
  identifier from the first rejected record. The $3 harness cap ended the
  run during editing at an estimated $3.002365, before it ran tests. Codex
  applied a smaller equivalent initialization fix and added the focused
  cold-checkpoint assertion. Transcript
  `/tmp/ctsm-flash-1017.5ilPWQ/run.jsonl`. Scope the next Flash brief to
  the first suspected predicate and keep the expensive coupled run in the
  supervisor's test queue.
- **Panama replay entry point.** Flash-1017 via Claude Code at isolated
  revision `abb7a4bdc`, estimated $4.343691. It produced two candidate files
  and reported seven fast CLI/config tests passed. Candidate remains in the
  worktree for review. The independent 49-record native run rejected record
  49 after committing 48, so coupled acceptance remains pending. Transcript
  `/tmp/ctsm-flash-1017.5ilPWQ/entrypoint.jsonl`.
  Codex integrated the candidate and reproduced a site/cohort phenology
  parameter mismatch in the standalone smoke. After correcting the binding,
  the full-archive smoke was relaunched. The separate diagnostic restart
  accepted record 97 and its third daily gate. Future CLI packages should
  include a trace of the first daily branch as well as parser tests.

## 2026-11-25

- **Replay throughput profiling (in progress).** Flash-1017 via Claude Code
  at isolated revision `00b767564` measured about 0.34 s per steady-state
  synthetic tropical record on CPU, with about 0.32 s in the physical
  adaptive solve. Both attempts were accepted. This profile directs the
  next experiment toward work inside the physical step. Quantify any gain
  separately on the Panama archive before changing the production replay.
  Transcript `/tmp/ctsm-flash-1017.5ilPWQ/throughput.jsonl`.
  The Richards conditional-guard prototype was slower in both synthetic
  replay comparisons. The median seconds per record were 0.446 versus
  0.399 and 0.463 versus 0.433 (candidate versus baseline). Both Panama
  runs accepted records 1778–1873, but the restart comparison found 34
  differing leaves. The candidate took 321.63 s versus 272.53 s for the
  baseline, including startup and compilation under shared load. Rejected
  the candidate based on the checkpoint mismatch and synthetic timings.
  Archive logs and endpoint checkpoints are in the transcript directory.
  The harness ended during a subsequent experiment when the host slept
  ($7.80 harness estimate for the package). The remaining `while_loop`
  candidate in the worktree has no verified archive result. Use a
  process-scoped `caffeinate` assertion for long local runs on macOS.

- **Production replay rejection at record 2534.** The baseline published
  record 2497, then rejected 2534. The interval validity gate failed,
  followed by the environment and transaction gates. Dynamics and
  biogeochemistry gates passed and all four reported budget residuals were
  within tolerance. The bounded replay from the retained checkpoint targets
  record 2533 in `/tmp/ctsm-flash-1017.5ilPWQ/record2534-repro.npz`.
  The single-record trace stopped at the 30 s floor after 198.75 s.
  The floor trial's 0.000531 mm water imbalance matches the Richards
  column residual. The top layer contributes 0.000527 mm. Surface
  routing and the aquifer gate passed. See `record2534-water-final.log`
  in the same directory.
  The standalone capture reproduced the failure at both 40 and 160
  Newton iterations. The isolated conservative redistribution prototype
  accepted all 12 records through 2545. The main checkout enables the
  correction for non-aquifer columns. Twelve adjacent tests and the new
  layer-closure and insufficient-supply regression passed. The scoped
  archive replay writes `record2534-scoped.log` in the same directory.

- **Production replay rejection at record 2551.** A clean bounded restart
  saved record 2550. The isolated land trace showed a 0.02338754 K
  soil surface-temperature root residual at the final 30 s attempt.
  Water, energy and the five component gates passed that attempt. A bounded
  relaxation experiment from checkpoint 2550 is running separately. The
  evidence is in `record2551-land.log` and `record2551-relax.log` in the
  transcript directory.

- **Production replay rejection at record 4789.** The humidity-branch fix
  cleared record 2551 and the production trajectory completed March. The
  isolated April restart saved record 4788. At record 4789 the interval
  advanced 1125 of 1800 s, then rejected the 30 s floor trial because its
  soil temperature root residual was about 0.000513 K. Component validity
  and the energy budget passed. The scalar bracket experiment left that
  residual unchanged. Holding humidity and backtracking Newton also failed.
  A residual probe found a zero crossing between 330.000 and 330.001 K,
  beyond the 330 K Newton ceiling. The bounded test with an expanded
  ceiling writes `record4789-warm.log`. See `record4789-probe.log` for the
  measured residual and vapor flux on both sides of the crossing.

- **Second Panama daily update.** Flash reached its read-only diagnosis cap
  at an estimated $2.166625 and suggested inactive-slot contamination as
  one possibility. The supervisor restart from record 48 narrowed the
  rejection to daily dynamics. The monthly gate failed downstream of the
  source transaction. Treat the inactive-slot explanation as unverified.
  Evidence is in `/tmp/ctsm-flash-1017.5ilPWQ/record49.jsonl` and
  `/tmp/ctsm-panama-params/native49-restart-gates.log`.

## 2026-11-20

| Package | Model and checkout | Evidence and disposition | Harness estimate |
| --- | --- | --- | --- |
| Cheng forcing preflight | DeepSeek Flash via Claude Code, isolated archive package | Agent validated all 168 months in a roughly 3-minute run. Codex replaced the agent's duplicate forcing reader with the existing `gpu_ctsm.io.forcing.load_forcing`, added the tool to the workspace, and verified the complete archive and incomplete-archive rejection. | $1.51 |
| Configured single-patch daily driver | DeepSeek Flash via Claude Code, `ctsm-flash-integration-JFLXlU` at `0f7db08c6` | Logged pytest output shows the focused recruitment/restart test passed in 308.01 s and the full file passed 8 tests in 1508.15 s. The agent fixed a scalar-to-PFT input shape issue and added coupled regression coverage. Codex reviewed and copied the tested two-file result into the local workspace, after checking both destination files against the original trial base and comparing the source trees. The isolated baseline is pinned at `eb922dffe`. | $11.51 |

- **Archive lesson.** Name the existing reader in the brief. Verify error paths
  with the same entry point used for the real data.
- **Driver lesson.** Check fixture shapes, cohort ordering and canopy cover
  before compiling the coupled trajectory. Keep full failure output. A
  filtered run lost the failing assertion and required another long run.
- **Local evidence.** Archive transcript
  `/tmp/ctsm-archive.xw59EO/archive.jsonl`, verified manifest
  `/tmp/ctsm-archive.xw59EO/verified-manifest.json`, driver transcript
  `/tmp/ctsm-flash.JFLXlU/driver-fixed-env.jsonl`, and driver checkout
  `/tmp/ctsm-flash.JFLXlU/worktree`.

The estimates total $13.02 for these two runs. Earlier trials are excluded.

## Historical input and cold-start packages

- **Replay configuration.** Flash's first candidate passed 22 tests using
  the real site, parameter table and forcing archive. Harness estimate $3.69.
  The review run stopped on HTTP 402. Codex integrated the candidate locally,
  required exact resampled timestamps and recorded a data hash for external
  longwave, and restricted the spinup schedule to a complete archive. All 29
  configuration and adjacent forcing tests passed. Logs are under
  `/tmp/ctsm-archive.xw59EO`.
- **Native cold-start soil.** Flash's first pass covered warm starts only
  ($1.77 harness estimate). The revision implements the pinned 272 K default
  and the native density-dependent liquid/ice split. The revision run ended
  on HTTP 402 after writing the code and tests. Codex reviewed it, integrated
  it, and reran all 16 focused CPU FP64 tests in the workspace (2.07 s).
  Evidence is under `/tmp/ctsm-cold-soil.lsWSVu`. Future briefs should
  inspect source defaults before choosing phase-specific scope.
- **Treefall and cold-start vegetation.** Both Flash runs ended on HTTP 402.
  Neither attempt produced a verified coupled result. Treat the provider
  error as an availability failure and keep it separate from the quality of
  the candidate diff.

### Panama replay throughput trial

DeepSeek Flash tested convergence-based early exit in the surface solve in an
isolated checkout. The matched Panama window from checkpoint 12097 through
12289 completed in 237.93 s for the baseline and 92.38 s for the candidate,
including startup. Codex independently checked all 305 checkpoint leaves for
bitwise equality. The earlier 32-record comparison also preserved all leaves
and took 97.84 s and 98.05 s, respectively. These single CPU timings share the
host with production replay. Variant attribution, repeat timings and gradient
review remain pending before integration.

From per-record instrumentation, excluding the first record in each run,
the median for the 192-record pair was 0.705 s baseline and 0.095 s with
both early exits. The outer solve alone yielded 0.313 s over the shorter
32-record window (baseline 0.704 s). Codex independently verified all 305
leaves for the outer-only checkpoint. Inner-only timing is pending.

Source review found that both changes are confined to the primal solve
callbacks of `jax.lax.custom_root`. The residuals and implicit tangent solves
are unchanged. The outer loop retains its explicit iteration cap. In the
canopy loop, each unconverged lane advances its counter, so the batch exits
when no lane is both unconverged and below the cap. Existing coupled gradient
and mixed-batch checks remain the integration gate.

Integrated both reviewed callbacks after 17 isolated canopy tests and 18
coupled tests passed against the combined source. The latter cover fractional
land, evolving land, mosaic and canopy energy, including gradient and batch
checks. The main checkout's focused implicit canopy gradient and independent
batch test also passed. The inner-only comparison preserved all 305 leaves and
had a 1.437 s median. The production replay continues with its loaded code
until a controlled restart can exercise the integrated callbacks.

### Panama decomposition producer wiring

Flash's first isolated patch recomputed the FATES scalars after drainage.
Source review found that CTSM passes the stored pre-drainage column scalars
to FATES. The revised patch uses the accepted pre-drainage snapshot and
adds a regression with distinct pre- and post-drainage states. Flash
reported four focused tests passing and 34 adjacent tests passing with
one isolated-copy asset test deselected. Review and integration remain
pending. In particular, verify the producer's cadence, compare against
the soil reaction path and run an actual midnight record. Preserve the
provisional-input 20195 replay fixture before updating checkpoint
provenance. Evidence is in `/tmp/ctsm-source-scalars.yOUGnr`.

The current CTSM driver runs the pre-drainage ecosystem call on each land
step with FATES BGC enabled. The same driver calls FATES dynamics on its
daily gate after drainage, with the stored carbon flux object. This ordering
supports using the current accepted pre-drainage pair at the daily gate.
Exact ELM archive cadence still needs comparison with the source version
used for that experiment.

### Laptop baseline regression triage

Flash traced the first three setup errors and environmental-day failure to
`vegetation_snow_rate_template` rejecting the existing
`hydrologic_layers` keyword from the source-record driver. Codex reviewed
and applied the matching optional argument and forwarded it to the plant
water template. Flash traced both paths successfully with JAX. Runtime
rechecks remain queued. The already running baseline imported the prior
version and its results describe that baseline.

The bounded record 20195 replay uses an immutable start archive in
`/tmp/ctsm-record20195.1kjTDE/start.npz`. Its replay and carbon phase
counters both read 20161, with 305 checkpoint leaves. SHA-256 is
`62c3f10db2293e7176486e656c464227e667999d883161b23afaf147358ac442`.
The queued command resumes from a separate working copy.

The bounded replay with integrated early exits resumed at 20161 and
published chunks at 20173 and 20185 before reproducing the original
record 20195 rejection. The final 60 s and 30 s attempts both failed at
1267.5 s elapsed. Flash is tracing that physical attempt from a copy of
the 20185 checkpoint in `/tmp/ctsm-record20195-flash.CbviNn`.

The isolated cold-start scalar replay logged 12m23s for one CPU
`jit_accept` compilation and entered another acceptance compilation
before its first 24-record checkpoint. Treat this as startup cost when
comparing laptop replay timings. The existing persistent cache was
enabled and the new scalar wiring still required compilation.

Candidate review confirmed that the checkpoint manifest pins the daily
decomposition algorithms, exponent, input snapshot, producer ordering and
layer count. The loader's strict configuration comparison will reject a
provisional unit-scalar checkpoint on the candidate path, so the cold
midnight replay tests the new configuration from its own initial state.

The isolated Panama cold replay passed records 24, 48 and 49 and exited
successfully. Both checkpoint counters are 49 and the daily input state is
`accepted_pre_drainage_soil`. Codex integrated the four reviewed candidate
files and reran the 12 checkout replay/scalar tests, all passing. Three
patch slots were allocated. This run did not establish reference parity
across multiple active patches or resolve provisional forcing choices.

The record 20195 trace showed that the soil root closed near 343.95 K
while the canopy root was pinned at 340 K after 40 iterations. The final
30 s attempt had canopy energy and humidity residuals of 0.8901177 and
0.000127238, above the existing 1e-5 and 1e-9 tolerances. The interval
heat residual was -0.0493701 W/m². The exploratory canopy-bound expansion
accepted 20195 from 20194 under the existing gates. The exploratory diff
remains isolated because it widened explicit bounds. The follow-up
requests opt-in recovery and a regression for caller-bound compatibility.

Verified the bounded first-week restart checkpoint at record 49 against
the exact 400 ppm forcing configuration. For historical failure windows,
the local legacy checkpoints have counters 2497 (`spinup.npz`), 2545
(`spinup-dry-layer.npz`), 4770 (`spinup-humidity.npz`), 11952
(`spinup-warm.npz`), and 20161 (`spinup-stress.npz`). Those trajectories
predate source scalar wiring and require a matching legacy replay for
diagnostics. New scientific trajectories start cold with identified inputs.

Current CTSM calls methane before SurfaceAlbedo. Panama computes next-step
optics before the soil/gas proposal, from accepted physical soil and the
post-dynamics canopy. The soil/gas proposal checks physical stores and
returns a biogeochemical checkpoint. It does not update the snow-free
soil state read by the optics producer. No direct methane-to-optics
dependency was found on this path. This observation is limited to the
current Panama implementation and does not certify the archived ELM order.
## 2026-11-29 monthly shortwave receipts

DeepSeek Flash implemented the single- and multi-patch receipts in an
isolated worktree. It reported 14 history, nine vegetated-land and two
production multi-patch fixture tests passed. Two CLI tests required site
data absent from the worktree. Codex reviewed and integrated the four-file
candidate, retained the normal checkpoint errors and verified 31 focused
tests in the main checkout, including all replay CLI tests. Archive FSR and
FSA agreement remains to be assessed. The harness estimated $9.72.
The transcript is `/tmp/ctsm-sw-history.mfiXHb/run.jsonl`.

For future packages, list the exact fast test selection and make the
required fixture paths available in the isolated worktree up front. The
agent repeated the multi-patch test while waiting on its first handle.
Keep one live handle per test and reuse the result.
