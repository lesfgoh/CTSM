"""Non-hydraulic canopy profiles from FatesPlantRespPhotosynthMod.

Layer arrays end in leaf layer; cohort/PFT scalars omit that axis. Masks are
structural, not exposure masks: snow-covered leaves still contribute total LAI
and nitrogen attenuation. Dynamic nutrient concentrations may be supplied as
leaf_n_top; reconstructing them from carbon/nutrient pools is a later step.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .rates import (BiophysicalRates, RateParameters, decay_coefficient_vcmax,
                    leaf_biophysical_rates, maintenance_respiration_atkin,
                    maintenance_respiration_ryan)


class CanopyProfiles(NamedTuple):
    cumulative_lai: jax.Array
    nitrogen_scaler: jax.Array
    respiration: jax.Array
    rates: BiophysicalRates


def canopy_profiles(total_lai, lai_above, vcmax25top, jmax25top, kp25top,
                    leaf_n_top, nitrogen_decay_slope, nitrogen_decay_intercept,
                    leaf_temperature, daylength_factor, btran,
                    rate_parameters: RateParameters, respiration_base,
                    *, active=True, respiration_model="ryan", pathway="c3",
                    respiration_decay_slope=None, respiration_decay_intercept=None,
                    growth_temperature=None, home_temperature=None, **rate_options):
    """Compute midpoint LAI, nitrogen, respiration and capacities per layer.

    LAI uses m2 leaf/m2 crown; leaf_n_top uses g N/m2 leaf. Ryan's base rate
    uses g C/g N/s; Atkin's uses umol C/m2 leaf/s. Other units and static rate
    switches follow ``rates.leaf_biophysical_rates``. Atkin requires growth
    temperature and both respiration decay coefficients. Inactive array slots
    may contain NaN, including in the enclosing cohort's scalar parameters.
    """
    lai, mask = jnp.broadcast_arrays(total_lai, jnp.asarray(active, dtype=bool))
    if lai.ndim == 0 or lai.shape[-1] == 0:
        raise ValueError("total_lai requires at least one leaf-layer slot")
    mask = mask.astype(bool)
    occupied = jnp.any(mask, axis=-1)
    lai = jnp.where(mask, lai, 0.)

    def layer_scalar(value, fallback=0.):
        return jnp.where(occupied, jnp.asarray(value), fallback)[..., None]

    cumulative = layer_scalar(lai_above) + jnp.cumsum(lai, axis=-1) - .5 * lai
    vc = layer_scalar(vcmax25top)
    nitrogen = jnp.exp(-decay_coefficient_vcmax(
        vc, layer_scalar(nitrogen_decay_slope), layer_scalar(nitrogen_decay_intercept)) * cumulative)
    temperature = layer_scalar(leaf_temperature, 298.15)
    growth = None if growth_temperature is None else layer_scalar(growth_temperature, 298.15)
    home = None if home_temperature is None else layer_scalar(home_temperature, 298.15)
    if respiration_model == "ryan":
        respiration = maintenance_respiration_ryan(
            layer_scalar(leaf_n_top), nitrogen, layer_scalar(respiration_base), temperature,
            pathway=pathway)
    elif respiration_model == "atkin":
        if growth is None or respiration_decay_slope is None or respiration_decay_intercept is None:
            raise ValueError("Atkin respiration requires growth temperature and decay coefficients")
        rdark_scaler = jnp.exp(-decay_coefficient_vcmax(
            vc, layer_scalar(respiration_decay_slope), layer_scalar(respiration_decay_intercept)) * cumulative)
        respiration = maintenance_respiration_atkin(
            layer_scalar(leaf_n_top), rdark_scaler, layer_scalar(respiration_base), temperature, growth)
    else:
        raise ValueError(f"unsupported respiration model: {respiration_model}")
    params = RateParameters(*(layer_scalar(x) for x in rate_parameters))
    rates = leaf_biophysical_rates(
        vc, layer_scalar(jmax25top), layer_scalar(kp25top), nitrogen, temperature,
        layer_scalar(daylength_factor), layer_scalar(btran), params, pathway=pathway,
        growth_temperature_k=growth, home_temperature_k=home, **rate_options)
    rates = BiophysicalRates(*(jnp.where(mask, x, 0.) for x in rates))
    return CanopyProfiles(jnp.where(mask, cumulative, 0.),
                          jnp.where(mask, nitrogen, 0.),
                          jnp.where(mask, respiration, 0.), rates)


class MappedLayers(NamedTuple):
    values: jax.Array
    valid: jax.Array  # per cohort; inactive cohorts are valid and return zero


def map_canopy_layers(values, canopy_index, pft_index, *, active=True) -> MappedLayers:
    """Gather (..., canopy, PFT, leaf) tables to (..., cohort, leaf).

    Indices are zero-based integer arrays ending in cohort. Invalid active
    indices return zeros and valid=False; callers must reject that result.
    Inactive indices may be -1. Leading axes must broadcast. No host I/O or
    topology decisions occur inside this gather.
    """
    values = jnp.asarray(values)
    if values.ndim < 3 or min(values.shape[-3:]) == 0:
        raise ValueError("values must end in nonempty (canopy, PFT, leaf) axes")
    canopy_index, pft_index, active = jnp.broadcast_arrays(
        jnp.asarray(canopy_index), jnp.asarray(pft_index), jnp.asarray(active, dtype=bool))
    if canopy_index.ndim == 0:
        raise ValueError("indices require a cohort axis")
    if not (jnp.issubdtype(canopy_index.dtype, jnp.integer) and jnp.issubdtype(pft_index.dtype, jnp.integer)):
        raise ValueError("canopy and PFT indices must be integers")
    nc, npft, nl = values.shape[-3:]
    batch = jnp.broadcast_shapes(values.shape[:-3], canopy_index.shape[:-1])
    values = jnp.broadcast_to(values, batch + values.shape[-3:]).reshape(batch + (nc * npft, nl))
    present = active & (canopy_index >= 0) & (canopy_index < nc) & (pft_index >= 0) & (pft_index < npft)
    index = jnp.where(present, canopy_index * npft + pft_index, 0)
    index = jnp.broadcast_to(index, batch + index.shape[-1:])
    gathered = jnp.take_along_axis(values, index[..., None], axis=-2)
    return MappedLayers(jnp.where(present[..., None], gathered, 0), jnp.broadcast_to(~active | present, batch + index.shape[-1:]))


def absorbed_par_to_leaf(leaf_area, absorbed_par):
    """FATES ConvertPar: absorbed W/m2 ground to umol photons/m2 leaf/s.

    This expects absorbed PAR from a radiation solver, not incident broadband
    FSDS. Leaves <=1e-10 m2/m2 ground or nonpositive radiation return zero.
    """
    area = jnp.asarray(leaf_area)
    usable = (area > 1e-10) & (absorbed_par > 1e-30)
    return jnp.where(usable, absorbed_par, 0.) * 4.6 / jnp.where(usable, area, 1.)
