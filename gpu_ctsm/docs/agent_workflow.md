# CTSM–FATES agent workflow

The [implementation plan](implementation_plan.md) owns the milestones and
scientific acceptance criteria. The [agent run log](agent_run_log.md) records
results and changes to this workflow. Use one brief per work package.

1. **Codex prepares the brief.** Pin the starting revision and identify any
   pending changes it needs. Name the native source or compiled fixture, the
   existing entry point and helpers to reuse, source defaults that affect the
   fixture, the expected edit area, a fast iteration check, and the coupled
   acceptance test. Include the exact test commands and expected invariants.
   Make the required local fixture files available in the isolated checkout
   before launch. Establish ownership of shared files before running
   packages concurrently.
2. **DeepSeek Flash implements in an isolated checkout.** Use the fast check to
   resolve fixture shapes, source ordering, and invariant failures before the
   coupled JAX run. Keep one live handle per test and poll that handle
   through completion. Run each long check once per relevant diff and reuse the
   established compilation cache where applicable. Keep the full output and
   exit status of each acceptance run. Report the final diff, exact test
   commands, results, and any unresolved
   failure. Keep test data, environments, compiler artifacts and raw logs out
   of the diff.
3. **Codex reviews and integrates.** Check source behavior, the actual diff and
   test output against the brief. Reuse the captured checks as review evidence
   when the tested diff, inputs and environment match. Rerun affected checks
   after changes or when the evidence is incomplete. Update the plan with
   verified milestone status and log the run. Label harness cost estimates and
   distinguish agent-reported tests from supervisor verification.
4. **Escalate a specific blocker when justified.** When Flash stops making
   progress, give DeepSeek Pro the smallest failing case, the relevant source,
   and the attempted fixes. Use a fresh brief for a fundamentally different
   task. On HTTP 402, stop submitting packages to that provider until access
   is restored. Record the failure and review any partial diff before
   resuming locally. Keep raw transcripts available for inspection outside
   the repository.

Use `deepseek-flash` in the existing local Claude Code harness. The official
DeepSeek endpoint currently serves V4.1-Flash-1017 under this alias. Record the
provider and resolved version when available. Judge the model by accepted
packages, review and rework required, and test time. See the
[DeepSeek release notes](https://api-docs.deepseek.com/updates/).

Prioritize profiling and replay throughput while the accepted Panama replay
continues. Give Flash scoped implementation, benchmark tooling, and focused
regression tests. Keep scientific acceptance, cross-module failures, candidate
integration, and replay checkpoint decisions with Codex. Run independent
packages concurrently only when their edits do not overlap and their tests
can share the available compute without slowing the replay materially.
Compare throughput candidates from the same checkpoint and forcing window,
checking restart equivalence and all budget gates before adopting a candidate.
Copy the pinned checkpoint to the exact path passed to `--checkpoint`.
Verify the checkpoint record counter and confirm the replay's `resuming from`
line before timing. A missing checkpoint path starts a fresh simulation.

Let long jobs publish checkpoints and logs independently. Review the replay
at a rejection, process exit or meaningful boundary such as a completed year.
Use local tools for routine checks. Bring the last accepted checkpoint and
the specific failure or result into the next Codex work package.

For a new numerical rejection, land the last accepted record before the
failure as a reusable diagnostic checkpoint. Panama replay writes this
automatically beside the chunk checkpoint as `*.before-record-N.npz`
when record N is rejected. Capture the failing leaf gate,
its inputs, and the record and substep coordinates in one diagnostic pass.
The replay log names the failed top-level gates and budget residuals.
Compile that instrumented replay only when the emitted diagnostics are
insufficient. Keep the production-path rerun to the pinned failure and the
agreed window. Run independent focused checks once for a byte-identical
candidate with matching inputs and environment, and broaden coverage when
the change crosses a subsystem boundary.

Use the CPU FP64 JUnit durations to choose small checks for patch iteration.
The November 26 baseline spent 424 s on the two-record trait gradient,
371 s on the pinned Panama cold checkpoint and 302 s on the treefall
restart. Rerun the relevant case when a patch affects it and keep the
full suite for the laptop acceptance gate.

For repeated replay compilation, capture `JAX_LOG_COMPILES=1` and
`JAX_EXPLAIN_CACHE_MISSES=1` on a bounded restart. Compare the
`jit_accept` and physics input signatures before changing the call
boundary. Weak versus explicit array dtypes are one candidate cause.
Require matching accepted checkpoint leaves and receipts before adopting
any dtype normalization.

Test tropical replay on JAX CPU FP64. Take subsequent packages from the
implementation plan. Keep reusable
instructions here and package-specific instructions under `agent_tasks/`.
Review the run log when preparing each brief. Fold recurring lessons into
this workflow and update the implementation plan when verified evidence
changes milestone status, dependencies or acceptance.
