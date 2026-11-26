"""FATES leaf kinetic constants, respiration, and biophysical rates.

These array functions port selected routines in ``LeafBiophysicsMod.F90``.
Continuous inputs may be broadcast over leaf layers, sites, and ensembles.
Model switches are Python arguments and should be static under ``jax.jit``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


R_GAS = 8.3144598  # J mol-1 K-1, FatesConstantsMod
T_REF = 298.15
GS_MIN = 101325.0 / (8314.4598 * 293.15) * 1.0e9 / 2.0e8


def temperature_activation(temp_k, activation_j_mol):
    """FATES ``ft1_f``; equals one at 25 C."""
    return jnp.exp(activation_j_mol / (R_GAS * T_REF) * (1.0 - T_REF / temp_k))


def temperature_inhibition(temp_k, deactivation_j_mol, entropy_j_mol_k):
    """FATES ``fth_f`` normalized using ``fth25_f``."""
    norm = 1.0 + jnp.exp(
        (-deactivation_j_mol + entropy_j_mol_k * T_REF) / (R_GAS * T_REF)
    )
    return norm / (
        1.0 + jnp.exp(
            (-deactivation_j_mol + entropy_j_mol_k * temp_k) / (R_GAS * temp_k)
        )
    )


class GasParameters(NamedTuple):
    kc: jax.Array
    ko: jax.Array
    co2_compensation: jax.Array


def canopy_gas_parameters(pressure_pa, oxygen_pa, leaf_temperature_k) -> GasParameters:
    """FATES ``GetCanopyGasParameters``.

    For temperatures outside (150, 350) K, FATES returns 1 Pa for all three
    kinetic constants. The branch is preserved for forward compatibility.
    """
    kc25 = 404.9e-6 * pressure_pa
    ko25 = 278.4e-3 * pressure_pa
    sco = 0.5 * 0.209 / 42.75e-6
    cp25 = 0.5 * oxygen_pa / sco
    valid = (leaf_temperature_k > 150.0) & (leaf_temperature_k < 350.0)
    return GasParameters(
        kc=jnp.where(valid, kc25 * temperature_activation(leaf_temperature_k, 79430.0), 1.0),
        ko=jnp.where(valid, ko25 * temperature_activation(leaf_temperature_k, 36380.0), 1.0),
        co2_compensation=jnp.where(
            valid, cp25 * temperature_activation(leaf_temperature_k, 37830.0), 1.0
        ),
    )


def maintenance_respiration_ryan(
    leaf_n_top_g_m2, nitrogen_scaler, base_rate_g_c_g_n_s, leaf_temperature_k, *, pathway="c3"
):
    """FATES ``LeafLayerMaintenanceRespiration_Ryan_1991``."""
    lmr25top = base_rate_g_c_g_n_s * 1.5**0.5 * leaf_n_top_g_m2 / (12.0e-9 * 1000.0)
    lmr25 = lmr25top * nitrogen_scaler
    if pathway == "c3":
        return lmr25 * temperature_activation(leaf_temperature_k, 46390.0) * (
            1.15912391 / (
                1.0 + jnp.exp(
                    (-150650.0 + 490.0 * leaf_temperature_k) / (R_GAS * leaf_temperature_k)
                )
            )
        )
    if pathway == "c4":
        lmr = lmr25 * 2.0 ** ((leaf_temperature_k - T_REF) / 10.0)
        return lmr / (1.0 + jnp.exp(1.3 * (leaf_temperature_k - 328.15)))
    raise ValueError(f"unsupported photosynthetic pathway: {pathway}")


def maintenance_respiration_atkin(
    leaf_n_top_g_m2, rdark_scaler, base_rate_umol_m2_s, leaf_temperature_k, growth_temperature_k
):
    """FATES ``LeafLayerMaintenanceRespiration_Atkin_etal_2017``.

    The FATES warning on a zero acclimated reference rate is represented by
    the returned zero rate, which can be checked by the caller.
    """
    reference = jnp.maximum(
        0.0,
        rdark_scaler * (
            base_rate_umol_m2_s
            + 0.2061 * leaf_n_top_g_m2
            - 0.0402 * jnp.maximum(0.0, growth_temperature_k - 273.15)
        ),
    )
    temp_c = leaf_temperature_k - 273.15
    return reference * jnp.exp(0.1012 * (temp_c - 25.0) - 0.0005 * (temp_c**2 - 25.0**2))


def decay_coefficient_vcmax(vcmax25top, slope, intercept):
    """FATES ``DecayCoeffVcmax``."""
    return jnp.exp(slope * vcmax25top - intercept)


def low_storage_respiration_factor(storage_fraction, curvature, intercept):
    """FATES ``LowstorageMainRespReduction`` for one PFT.

    ``storage_fraction`` is storage relative to its leaf target. The two
    parameters are the FATES curvature and throttling intercept.
    """
    curved = jnp.abs(curvature - 1.0) > 1.0e-30
    denominator = jnp.where(curved, 1.0 - curvature, 1.0)
    reduction = (1.0 - curvature**storage_fraction) / denominator
    reduction = jnp.where(curved, reduction, storage_fraction)
    return jnp.where(
        storage_fraction < 1.0,
        (1.0 - intercept) + intercept * reduction,
        1.0,
    )


class RateParameters(NamedTuple):
    """PFT parameters needed by ``LeafLayerBiophysicalRates``."""

    vcmaxha: jax.Array
    jmaxha: jax.Array
    vcmaxhd: jax.Array
    jmaxhd: jax.Array
    vcmaxse: jax.Array
    jmaxse: jax.Array
    stomatal_intercept: jax.Array
    ball_berry_slope: jax.Array
    medlyn_slope: jax.Array


class BiophysicalRates(NamedTuple):
    vcmax: jax.Array
    jmax: jax.Array
    kp: jax.Array
    gs0: jax.Array
    gs1: jax.Array
    gs2: jax.Array


def leaf_biophysical_rates(
    vcmax25top,
    jmax25top,
    kp25,
    nitrogen_scaler,
    leaf_temperature_k,
    daylength_factor,
    btran,
    params: RateParameters,
    *,
    pathway="c3",
    stomatal="ball_berry",
    temperature_acclimation="none",
    daylength_enabled=False,
    assimilation_stress_model=1,
    stomatal_stress_model=1,
    growth_temperature_k=None,
    home_temperature_k=None,
) -> BiophysicalRates:
    """Port of FATES ``LeafLayerBiophysicalRates``.

    Stress switch values match the FATES integer constants. Temperatures for
    acclimation are required only when that option is selected. The active
    FATES source disables the optional lower caps on vcmax and jmax.
    """
    if pathway not in ("c3", "c4") or stomatal not in ("ball_berry", "medlyn"):
        raise ValueError("unsupported photosynthetic or stomatal model")
    if assimilation_stress_model not in (0, 1, 2) or stomatal_stress_model not in range(6):
        raise ValueError("unsupported FATES stress switch")
    if temperature_acclimation == "none":
        vc_ha, j_ha = params.vcmaxha, params.jmaxha
        vc_hd, j_hd = params.vcmaxhd, params.jmaxhd
        vc_se, j_se = params.vcmaxse, params.jmaxse
        jvr = None
    elif temperature_acclimation == "kumarathunge":
        if growth_temperature_k is None or home_temperature_k is None:
            raise ValueError("growth and home temperatures are required for acclimation")
        growth_c = growth_temperature_k - 273.15
        home_c = home_temperature_k - 273.15
        vc_ha, j_ha = (42.6 + 1.14 * growth_c) * 1000.0, 40710.0
        vc_hd, j_hd = 200000.0, 200000.0
        vc_se = 645.13 - 0.38 * growth_c
        j_se = 658.77 - 0.84 * home_c - 0.52 * (growth_c - home_c)
        jvr = 2.56 - 0.0375 * home_c - 0.0202 * (growth_c - home_c)
    else:
        raise ValueError(f"unsupported temperature acclimation model: {temperature_acclimation}")

    daylength = daylength_factor if daylength_enabled else 1.0
    vcmax25 = vcmax25top * nitrogen_scaler * daylength
    jmax25 = jmax25top * nitrogen_scaler * daylength if jvr is None else vcmax25 * jvr
    if pathway == "c3":
        vcmax = vcmax25 * temperature_activation(leaf_temperature_k, vc_ha) * (
            temperature_inhibition(leaf_temperature_k, vc_hd, vc_se)
        )
        kp = jnp.zeros_like(vcmax) - 9999.0
    else:
        vcmax = vcmax25 * 2.0 ** ((leaf_temperature_k - T_REF) / 10.0)
        vcmax = vcmax / (1.0 + jnp.exp(0.2 * (288.15 - leaf_temperature_k)))
        vcmax = vcmax / (1.0 + jnp.exp(0.3 * (leaf_temperature_k - 313.15)))
        kp = kp25 * nitrogen_scaler * 2.0 ** ((jnp.minimum(leaf_temperature_k, 310.0) - T_REF) / 10.0)
    jmax = jmax25 * temperature_activation(leaf_temperature_k, j_ha) * (
        temperature_inhibition(leaf_temperature_k, j_hd, j_se)
    )
    if assimilation_stress_model != 0:
        vcmax = vcmax * btran
    if assimilation_stress_model == 2:
        jmax = jmax * btran

    intercept_stressed = stomatal_stress_model in (1, 3, 5)
    gs0 = jnp.maximum(GS_MIN, params.stomatal_intercept * (btran if intercept_stressed else 1.0))
    slope = params.medlyn_slope if stomatal == "medlyn" else params.ball_berry_slope
    gs2 = jnp.ones_like(gs0)
    if stomatal_stress_model in (2, 3):
        gs1 = slope * btran
    elif stomatal_stress_model in (4, 5):
        gs1 = slope
        if stomatal == "medlyn":
            gs2 = jnp.ones_like(gs0) * btran
    else:
        gs1 = slope
    return BiophysicalRates(vcmax, jmax, kp, gs0, gs1, gs2)
