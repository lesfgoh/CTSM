"""Site canopy update after the source patch and litter export stages."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..demography.canopy import organize_canopy
from ..demography.canopy_spread import canopy_spread
from ..demography.fusion import FusionExtra


class SourceCanopyDynamics(NamedTuple):
    patches: object
    spread: object
    top_woody_area: object
    valid: object


def organize_patch_canopy(patch, crown_geometry, fusion_geometry, litter_mapping, **options):
    """Run the native canopy kernel and retain the complete patch payload."""
    organized = organize_canopy(
        patch.cohorts, patch.litter.pools, patch.area, crown_geometry,
        fusion_geometry, litter_mapping, initial_memory=patch.canopy,
        initial_zstar=patch.zstar, **options)
    updated = patch._replace(
        cohorts=organized.inventory, canopy=organized.memory,
        layers=organized.layers.astype(patch.layers.dtype), zstar=organized.zstar,
        litter=patch.litter._replace(pools=organized.litter))
    return FusionExtra(updated, organized.valid)


def source_canopy_dynamics(patches, spread, site_area, closure_threshold,
                           geometry, woody, organize):
    """Refresh crowns at old spread, then organize patches at new spread.

    geometry(patch, spread) returns per-individual area and validity.
    woody(patch) maps the current cohort PFTs to their woody flags.
    organize(patch, spread) returns the patch and its acceptance flag.
    """
    def measure(patch):
        def active(patch):
            s = patch.cohorts
            crown = geometry(patch, spread)
            area = jnp.where(s.active, crown.value, 0.) * jnp.where(s.active, s.number, 0.)
            return area, woody(patch), jnp.all(jnp.where(s.active, crown.valid, True))

        def inactive(patch):
            return (jnp.zeros_like(patch.cohorts.number),
                    jnp.zeros_like(patch.cohorts.active), jnp.array(True))

        return jax.lax.cond(patch.active, active, inactive, patch)

    area, wood, measured = jax.lax.map(measure, patches)
    active = patches.active[:, None] & patches.cohorts.active
    proposed = canopy_spread(spread, area[::-1], wood[::-1],
        patches.cohorts.canopy_layer[::-1], active[::-1], site_area, closure_threshold)

    def update(patch):
        return jax.lax.cond(patch.active & proposed.valid & jnp.all(measured),
            lambda p: organize(p, proposed.spread),
            lambda p: FusionExtra(p, jnp.array(True)), patch)

    # Source traverses patches oldest first.
    updated, accepted = jax.lax.map(update, jax.tree.map(lambda x: x[::-1], patches))
    updated = jax.tree.map(lambda x: x[::-1], updated)
    valid = proposed.valid & jnp.all(measured & accepted)
    selected = jax.tree.map(lambda new, old: jnp.where(valid, new, old), updated, patches)
    return SourceCanopyDynamics(selected, jnp.where(valid, proposed.spread, spread),
                                 proposed.top_woody_area, valid)
