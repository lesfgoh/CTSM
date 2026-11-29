"""FATES leaf CO2 balance for C3/C4 and Ball-Berry/Medlyn options.

This is a single leaf layer under prescribed radiation, temperature, humidity
and photosynthetic capacities. The root is differentiated implicitly. The
This module follows the equations in ``LeafBiophysicsMod.CiFunc`` and the
trivial dark branch of ``LeafLayerPhotosynthesis``. Its root finder uses a
fixed 54-step bracketed solve with an implicit derivative; it does not
reproduce the original iteration count or fallback path.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .leaf import (
    _quadratic_roots,
    pep_c4,
    rubisco_c3,
    rubp_c3,
    rubp_c4,
    saturation_specific_humidity,
    stomatal_conductance_ball_berry,
    stomatal_conductance_medlyn,
)


class LeafInputs(NamedTuple):
    """Leaf inputs in FATES units, each scalar or a broadcast-compatible array.

    ``par`` is absorbed PAR in umol photons/m2 leaf/s; ``vcmax``, ``jmax``,
    ``lmr``, ``gs0`` and ``gb`` use umol/m2 leaf/s; pressures use Pa; ``gs1``
    and ``fnps`` are dimensionless. ``co2_cpoint``, ``kc`` and ``ko`` are the
    temperature-adjusted leaf kinetic constants.
    """

    par: jax.Array
    vcmax: jax.Array
    jmax: jax.Array
    lmr: jax.Array
    fnps: jax.Array
    gs0: jax.Array
    gs1: jax.Array
    gb: jax.Array
    pressure: jax.Array
    co2: jax.Array
    oxygen: jax.Array
    vapor: jax.Array
    leaf_temperature: jax.Array
    co2_cpoint: jax.Array
    kc: jax.Array
    ko: jax.Array
    kp: jax.Array = 0.0
    gs2: jax.Array = 1.0
    veg_esat: jax.Array | None = None


class LeafOutput(NamedTuple):
    gross: jax.Array
    net: jax.Array
    stomatal_conductance: jax.Array
    ci: jax.Array
    residual_pa: jax.Array
    converged: jax.Array
    c13_discrimination: jax.Array


def ci_balance(
    ci,
    inputs: LeafInputs,
    *,
    pathway: str = "c3",
    stomatal: str = "ball_berry",
    assimilation: str = "net",
    electron_transport: str = "fvcb",
):
    """Port of FATES ``CiFunc`` for the selected model configuration.

    Returns ``(ci - predicted_ci, gross, net, stomatal_conductance)``.
    The caller should supply valid leaf conditions and a positive ci.
    """
    if pathway not in ("c3", "c4"):
        raise ValueError(f"unsupported photosynthetic pathway: {pathway}")
    if stomatal not in ("ball_berry", "medlyn"):
        raise ValueError(f"unsupported stomatal model: {stomatal}")
    if assimilation not in ("net", "gross") or (stomatal == "medlyn" and assimilation == "gross"):
        raise ValueError(f"unsupported stomatal assimilation choice: {assimilation}")
    if electron_transport not in ("fvcb", "jb"):
        raise ValueError(f"unsupported electron transport model: {electron_transport}")

    if inputs.veg_esat is None:
        _, esat = saturation_specific_humidity(inputs.leaf_temperature, inputs.pressure)
    else:
        esat = inputs.veg_esat
    if pathway == "c3":
        ac = rubisco_c3(
            inputs.vcmax, ci, inputs.oxygen, inputs.co2_cpoint, inputs.kc, inputs.ko
        )
        aj = rubp_c3(
            inputs.par, inputs.jmax, inputs.fnps, ci, inputs.co2_cpoint,
            model=electron_transport,
        )
        gross = jnp.minimum(ac, aj)
    else:
        aj = rubp_c4(inputs.par)
        ap = pep_c4(ci, inputs.kp, inputs.pressure)
        r1, r2 = _quadratic_roots(0.98, -(inputs.vcmax + aj), inputs.vcmax * aj)
        ai = jnp.minimum(r1, r2)
        r1, r2 = _quadratic_roots(0.95, -(ai + ap), ai * ap)
        gross = jnp.minimum(r1, r2)
    net = gross - inputs.lmr
    a_gs = gross if assimilation == "gross" else net
    leaf_co2 = jnp.maximum(
        inputs.co2 - 1.4 * a_gs * inputs.pressure / inputs.gb,
        1.0e-6,
    )
    if stomatal == "ball_berry":
        gs = stomatal_conductance_ball_berry(
            a_gs, net, esat, inputs.vapor, inputs.gs0, inputs.gs1,
            leaf_co2, inputs.pressure, inputs.gb,
        )
    else:
        gs = stomatal_conductance_medlyn(
            net, esat, inputs.vapor, inputs.gs0, inputs.gs1, inputs.gs2,
            leaf_co2, inputs.pressure, inputs.gb,
        )
    predicted_ci = inputs.co2 - net * inputs.pressure * (
        1.4 * gs + 1.6 * inputs.gb
    ) / (inputs.gb * gs)
    return ci - predicted_ci, gross, net, gs


def _bisect_root(residual, lower, upper):
    """A fixed-length vectorized bisection for stable compiled execution."""
    def body(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) * 0.5
        value = residual(mid)
        lo = jnp.where(value < 0.0, mid, lo)
        hi = jnp.where(value >= 0.0, mid, hi)
        return lo, hi

    lo, hi = jax.lax.fori_loop(0, 54, body, (lower, upper))
    return (lo + hi) * 0.5


def solve_leaf(
    inputs: LeafInputs,
    tolerance_pa: float = 1.0e-6,
    *,
    pathway: str = "c3",
    stomatal: str = "ball_berry",
    assimilation: str = "net",
    electron_transport: str = "fvcb",
) -> LeafOutput:
    """Solve intracellular CO2 and return implicitly differentiated fluxes.

    The upper bracket also covers respiration at minimum stomatal conductance.
    ``converged`` signals whether the bracket and residual tolerance were satisfied. Discard
    unconverged results. Dark leaves take the same trivial gross/net/gs branch
    as FATES; their ci is reported as canopy CO2 for a defined output.
    """
    # Every physical input may introduce a batch dimension, not only PAR/CO2.
    shape = jnp.broadcast_shapes(*(jnp.shape(x) for x in inputs if x is not None))
    inputs = LeafInputs(*(None if x is None else jnp.broadcast_to(x, shape) for x in inputs))
    upper = jnp.maximum(2000.0, 2.0 * inputs.co2)
    # FATES CiMinMax uses this maximum resistance. At zero gross uptake
    # the full maintenance respiration must diffuse through that resistance.
    maximum_resistance = 1.25 * (1.4 / inputs.gb + 1.6 / inputs.gs0)
    respiration_bound = inputs.co2 + inputs.lmr * inputs.pressure * maximum_resistance
    upper = jnp.maximum(upper, respiration_bound)
    lower = jnp.zeros_like(upper)

    def residual(ci):
        return ci_balance(
            ci, inputs, pathway=pathway, stomatal=stomatal,
            assimilation=assimilation, electron_transport=electron_transport,
        )[0]

    def solve(f, initial_guess):
        del initial_guess
        return _bisect_root(f, lower, upper)

    def tangent_solve(linear_map, y):
        return y / linear_map(jnp.ones_like(y))

    ci = jax.lax.custom_root(residual, (lower + upper) * 0.5, solve, tangent_solve)
    error, gross, net, gs = ci_balance(
        ci, inputs, pathway=pathway, stomatal=stomatal,
        assimilation=assimilation, electron_transport=electron_transport,
    )
    bracketed = (residual(lower) <= 0.0) & (residual(upper) >= 0.0)
    light = inputs.par >= 1.0e-30
    c13 = 4.4 + (27.0 - 4.4) * jnp.clip(ci, 0.0, inputs.co2) / inputs.co2
    return LeafOutput(
        gross=jnp.where(light, gross, 0.0),
        net=jnp.where(light, net, -inputs.lmr),
        stomatal_conductance=jnp.where(light, gs, inputs.gs0),
        ci=jnp.where(light, ci, inputs.co2),
        residual_pa=jnp.where(light, error, 0.0),
        converged=jnp.where(light, bracketed & (jnp.abs(error) <= tolerance_pa), True),
        c13_discrimination=jnp.where(light, c13, 0.0),
    )


def solve_c3_ball_berry(inputs: LeafInputs, tolerance_pa: float = 1.0e-6) -> LeafOutput:
    """Compatibility name for the original C3/Ball-Berry leaf slice."""
    return solve_leaf(inputs, tolerance_pa)
