# Local model data

This directory is for large, local-only artifacts used by the GPU CTSM-FATES
work. Do not commit model inputs, restarts, history files, or generated output.

Use these locations for new data:

```text
data/reference/   # pinned CTSM/FATES outputs used for comparison
data/forcing/     # prescribed meteorology and atmospheric drivers
data/restart/     # initial/restart states
data/parameters/  # external parameter files
data/generated/   # GPU model outputs and diagnostic products
```

The Cheng et al. experiment is preserved as a single bundle under
`data/reference/`, including its forcing, static inputs, observations,
parameter ensemble, and model output. See
`docs/cheng_etal_elmfates_history.md` for its inventory, schemas, testing roles,
known metadata gaps, and representative checksums.

A symlink is fine when an original artifact must remain in a shared input-data
store. Keep a compact manifest alongside each future data group with the
upstream source, CTSM/FATES revision, configuration, checksum, and
units/conventions.
