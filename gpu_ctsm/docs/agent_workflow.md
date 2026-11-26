# CTSM–FATES agent workflow

The [implementation plan](implementation_plan.md) owns the milestones and
scientific acceptance criteria. The [agent run log](agent_run_log.md) records
results and changes to this workflow. Use one brief per work package.

1. **Codex prepares the brief.** Pin the starting revision and identify any
   pending changes it needs. Name the native source or compiled fixture, the
   existing entry point and helpers to reuse, source defaults that affect the
   fixture, the expected edit area, a fast iteration check, and the coupled
   acceptance test. Include the exact test commands and expected invariants.
   Establish ownership of shared files before running packages concurrently.
2. **DeepSeek Flash implements in an isolated checkout.** Use the fast check to
   resolve fixture shapes, source ordering, and invariant failures before the
   coupled JAX run. Run each long check once per relevant diff and reuse the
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

Test tropical replay on JAX CPU FP64. Take subsequent packages from the
implementation plan. Keep reusable
instructions here and package-specific instructions under `agent_tasks/`.
Review the run log when preparing each brief. Fold recurring lessons into
this workflow and update the implementation plan when verified evidence
changes milestone status, dependencies or acceptance.
