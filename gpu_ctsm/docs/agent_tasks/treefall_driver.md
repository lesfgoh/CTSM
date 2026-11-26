# Exercise treefall through the tropical source driver

Start from a reviewed single-patch recruitment baseline. Its current status
and checkout are recorded in the [run log](../agent_run_log.md). The reviewed isolated baseline is `eb922dffe`. Launch from `gpu_ctsm`
and resolve source paths from there.

Extend the synthetic tropical driver fixture to trigger positive native
treefall demand with room for a new patch. Use the normal environmental-record
entry point in [source_environmental_record.py](../../examples/source_environmental_record.py)
and reuse the grouped transfer, litter and cohort producers described in
[`docs/patch_dynamics.md`](../patch_dynamics.md). Work in the driver and its tests.
Keep unrelated disturbance modes and historical initialization outside this
package. Retain explicit failure for unsupported nonzero demand.

From `gpu_ctsm`, use the following existing component check to iterate on the
treefall setup and journals before compiling the coupled test.

```sh
PYTHONPATH=src:examples .venv/bin/python -m pytest -q tests/test_treefall_spawning.py::test_actual_group_spawning_sums_youngest_first_transfers_oldest_first_and_cleans_new_patch
```

The coupled acceptance test must show that:

- A daily gate commits positive treefall area, changes patch topology and
  produces live donor and new-patch cohorts. Patch area, counts, and
  plant/litter/seed carbon reconcile with the source transfer and death
  journals. A rejected proposal preserves the previous checkpoint.
- The following record consumes rebuilt patch optics, patch temperature and
  water-stress inputs, updated cohort carbon slots, and accepted plant-water
  integrals. Water, energy, carbon and nitrogen satisfy existing tolerances.
- Exact checkpoint save/load preserves the topology and payload. Resuming
  from that checkpoint produces the same next state as uninterrupted
  execution.

Run the focused coupled test, then the full `tests/test_tropical_source_record.py`
file on JAX CPU FP64. Retain full output and record the actual test durations
and results in the [agent run log](../agent_run_log.md).
