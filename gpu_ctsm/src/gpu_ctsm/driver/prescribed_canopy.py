"""Compose prescribed leaf layers, cohorts and patch diagnostics.

Inputs end in (..., cohort, leaf), with an additional sun/shade axis for
LeafInputs and leaf_area. Leading axes may batch sites, members and patches.
This is a flux evaluation at prescribed canopy conditions, not a land step.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeophys.canopy import (CohortFluxes, LayerFluxes, PatchFluxes,
                                reduce_cohorts_to_patch,
                                scale_leaf_fluxes_to_cohort, solve_sunshade)
from ..biogeophys.photosynthesis import LeafInputs


class PrescribedCanopyOutput(NamedTuple):
    layers: LayerFluxes
    cohorts: CohortFluxes
    patch: PatchFluxes
    converged: jax.Array  # per patch; reject a false flag before using fluxes


def solve_prescribed_canopy(inputs: LeafInputs, sunlit_fraction, leaf_area,
                             exposed_lai, respiration, crown_area, plant_density,
                             boundary_resistance, pressure, leaf_temperature,
                             maintenance_factor=1., *, active=True,
                             mapping_valid=True, **leaf_options) -> PrescribedCanopyOutput:
    """Evaluate a prescribed canopy with explicit masks and failure propagation.

    ``active`` is a structural (..., cohort, leaf) mask. ``mapping_valid`` is
    per cohort, e.g. from map_canopy_layers; invalid mappings fail the patch.
    All exposed_lai values refer to area per crown, before crown_area scaling.
    Environment arguments after density are per patch; LeafInputs must use
    consistent pressure/temperature and molar boundary conductance. Hydraulic
    corrections, stem/root respiration and vegetation evolution are deferred.
    """
    area = jnp.asarray(leaf_area)
    if area.ndim < 3:
        raise ValueError("leaf_area requires (cohort, leaf, sunshade) axes")
    mask = jnp.broadcast_to(jnp.asarray(active, dtype=bool), area.shape[:-1])
    cohort_active = jnp.any(mask, axis=-1)
    layers = solve_sunshade(inputs, sunlit_fraction, area, mask, **leaf_options)
    cohorts = scale_leaf_fluxes_to_cohort(
        layers.gross, respiration, layers.stomatal_resistance, exposed_lai,
        layers.c13_discrimination, crown_area, plant_density,
        jnp.asarray(boundary_resistance)[..., None], maintenance_factor, active=mask)
    patch = reduce_cohorts_to_patch(cohorts, plant_density, boundary_resistance,
                                    pressure, leaf_temperature, active=cohort_active)
    convergence = (patch.valid & jnp.all(layers.converged, axis=(-2, -1))
                   & jnp.all(jnp.broadcast_to(mapping_valid, cohort_active.shape), axis=-1))
    return PrescribedCanopyOutput(layers, cohorts, patch, convergence)
