"""Prescribed-canopy slice of FatesPlantRespPhotosynthMod.

Leading axes are arbitrary batches (member/site/patch/cohort); the last axis
is leaf layer. Sun/shade inputs have an additional final axis of length two.
Radiation, leaf capacities and canopy structure are prescribed, not evolved.
Model switches apply to a whole batch; group PFTs by their static options.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .leaf import velocity_to_molar_conductance
from .photosynthesis import LeafInputs, solve_leaf


class LayerFluxes(NamedTuple):
    gross: jax.Array  # umol C / m2 leaf / s
    net: jax.Array
    stomatal_resistance: jax.Array  # s/m
    c13_discrimination: jax.Array
    converged: jax.Array


def solve_sunshade(inputs: LeafInputs, sunlit_fraction, leaf_area, active=True,
                   **leaf_options) -> LayerFluxes:
    """FATES sun/shade averaging with prescribed absorbed PAR per leaf area.

    ``leaf_area`` has shape (..., layer, 2), in m2 leaf/m2 ground; it controls
    the source's nearzero skip. ``active`` and ``sunlit_fraction`` omit the
    sun/shade axis. Missing leaves contribute minimum conductance (1/2e8 m/s)
    but no carbon flux. Padded leaves are sanitized *before* the nonlinear
    solve, so NaN padding cannot poison values or gradients. Active inputs
    must be physical. Hydraulic humidity corrections are not included.
    """
    leaf_area = jnp.asarray(leaf_area)
    if leaf_area.ndim < 2 or leaf_area.shape[-1] != 2:
        raise ValueError("leaf_area must end in (layer, sunshade=2)")
    active = jnp.broadcast_to(jnp.asarray(active, dtype=bool), leaf_area.shape[:-1])
    present = active[..., None] & (leaf_area >= 1e-30)
    # A regular lit leaf avoids singular derivatives in unused nonlinear paths.
    fallback = LeafInputs(900., 90., 150., 1., .1, 100., 9., 1e6,
                          101325., 40., 21000., 1000., 298.15, 4., 40.,
                          30000., 20000., 1., 3000.)
    safe = LeafInputs(*(None if x is None else jnp.where(present, x, default)
                        for x, default in zip(inputs, fallback)))
    out = solve_leaf(safe, **leaf_options)
    fraction = jnp.where(active, sunlit_fraction, .5)
    weights = jnp.stack((fraction, 1. - fraction), axis=-1)

    def average(value):
        return jnp.sum(weights * jnp.where(present, value, 0.), axis=-1)

    conversion = velocity_to_molar_conductance(safe.pressure, safe.leaf_temperature)
    conductance = jnp.sum(weights * jnp.where(
        present, out.stomatal_conductance / conversion, 1. / 2e8), axis=-1)
    return LayerFluxes(average(out.gross), average(out.net), 1. / conductance,
                       average(out.c13_discrimination),
                       jnp.all(~present | out.converged, axis=-1))


class CohortFluxes(NamedTuple):
    conductance_leaf_area: jax.Array  # (m/s) * (m2 leaf/m2 ground); unnormalized
    gpp: jax.Array  # kg C / individual / s
    dark_respiration: jax.Array  # kg C / individual / s
    c13_discrimination: jax.Array
    exposed_leaf_area: jax.Array  # m2 leaf/m2 ground


def scale_leaf_fluxes_to_cohort(gross, respiration, stomatal_resistance,
                                 exposed_lai, c13_discrimination, crown_area,
                                 plant_density, boundary_resistance,
                                 maintenance_factor=1., *, active=True) -> CohortFluxes:
    """Port ``ScaleLeafLayerFluxToCohort`` over the final (layer) axis.

    Inputs: fluxes in umol C/m2 leaf/s, resistances in s/m, LAI in m2/m2
    crown, crown_area in m2 crown/m2 ground, density in individuals/m2 ground.
    Cohort scalars omit the layer axis. Active cohorts require positive
    density. Masks may contain holes; masked payloads may be NaN. Empty
    cohorts return zero, including when their density is zero.

    Preserve the source's isotope weighting over all but the last active
    layer. For <=1 active layer the Fortran output is unassigned; this API
    defines it as zero. This is a documented extension, not parity evidence.
    """
    gross, respiration, resistance, lai, isotope, mask = jnp.broadcast_arrays(
        gross, respiration, stomatal_resistance, exposed_lai,
        c13_discrimination, jnp.asarray(active, dtype=bool))
    if gross.ndim == 0 or gross.shape[-1] == 0:
        raise ValueError("layer inputs require at least one slot on the final leaf-layer axis")
    mask = mask.astype(bool)
    has_layers = jnp.any(mask, axis=-1)
    gross, respiration, lai, isotope = (
        jnp.where(mask, x, 0.) for x in (gross, respiration, lai, isotope))
    area = lai * jnp.where(has_layers, crown_area, 0.)[..., None]
    rb = jnp.where(has_layers, boundary_resistance, 0.)[..., None]
    denominator = jnp.where(mask, resistance + rb, 1.)
    density = jnp.where(has_layers, plant_density, 1.)
    factor = jnp.where(has_layers, maintenance_factor, 0.)
    # Identify the final active slot rather than the final padded slot.
    index = jnp.arange(gross.shape[-1])
    last = jnp.max(jnp.where(mask, index, -1), axis=-1)
    isotope_mask = mask & (index < last[..., None])
    weight = jnp.where(isotope_mask, gross * lai, 0.)
    weight_sum = jnp.sum(weight, axis=-1)
    isotope_mean = jnp.sum(isotope * weight, axis=-1) / jnp.where(weight_sum != 0., weight_sum, 1.)
    return CohortFluxes(
        jnp.sum(area / denominator, axis=-1),
        jnp.sum(gross * area, axis=-1) * 12e-9 / density,
        jnp.sum(respiration * area, axis=-1) * 12e-9 * factor / density,
        isotope_mean,
        jnp.sum(area, axis=-1),
    )


class PatchFluxes(NamedTuple):
    leaf_gpp: jax.Array  # kg C / m2 ground / s
    leaf_dark_respiration: jax.Array  # kg C / m2 ground / s
    exposed_lai: jax.Array
    stomatal_resistance: jax.Array  # s/m; same for host sunlit/shaded outputs
    stomatal_conductance: jax.Array  # umol / m2 leaf / s
    boundary_conductance: jax.Array  # umol / m2 leaf / s
    valid: jax.Array


def reduce_cohorts_to_patch(cohorts: CohortFluxes, plant_density,
                             boundary_resistance, pressure, leaf_temperature,
                             *, active=True) -> PatchFluxes:
    """FATES patch leaf conductance normalization and leaf carbon totals.

    Cohort fields end in a cohort axis; environment fields omit that axis.
    Carbon rates per individual are multiplied by density exactly once.
    Combined conductance and leaf area are already per ground area and are
    summed without density weights. The FATES error for combined resistance
    smaller than boundary resistance is represented by valid=False.
    """
    mask = jnp.broadcast_to(jnp.asarray(active, dtype=bool), jnp.shape(cohorts.gpp))
    density = jnp.where(mask, plant_density, 0.)
    def total(x):
        return jnp.sum(jnp.where(mask, x, 0.), axis=-1)
    area = total(cohorts.exposed_leaf_area)
    combined = total(cohorts.conductance_leaf_area) / jnp.where(area > 1e-30, area, 1.)
    above_minimum = (area > 1e-30) & (combined > 1. / 2e8)
    rs = jnp.where(above_minimum,
                   1. / jnp.where(above_minimum, combined, 1.) - boundary_resistance,
                   2e8)
    conversion = velocity_to_molar_conductance(pressure, leaf_temperature)
    finite_cohorts = jnp.all(jnp.stack([
        jnp.all(~mask | jnp.isfinite(x), axis=-1) for x in cohorts
    ]), axis=0)
    valid = (finite_cohorts & jnp.isfinite(combined) & (combined >= 0.)
             & jnp.isfinite(pressure) & (pressure > 0.)
             & jnp.isfinite(leaf_temperature) & (leaf_temperature > 0.)
             & jnp.isfinite(rs) & (rs > 0.) & (boundary_resistance > 0.)
             & jnp.isfinite(area) & (area >= 0.)
             & jnp.all(~mask | (jnp.isfinite(density) & (density > 0.)), axis=-1))
    gpp = total(jnp.where(mask, cohorts.gpp, 0.) * density)
    respiration = total(jnp.where(mask, cohorts.dark_respiration, 0.) * density)
    valid = valid & jnp.isfinite(gpp) & jnp.isfinite(respiration)
    return PatchFluxes(gpp, respiration, area, rs,
                       conversion / jnp.where(rs > 0., rs, 1.),
                       conversion / boundary_resistance, valid)
