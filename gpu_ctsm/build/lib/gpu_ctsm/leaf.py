"""Array versions of selected FATES LeafBiophysicsMod routines.

All functions accept broadcast-compatible JAX arrays. Inputs and outputs use
the units of the corresponding Fortran routines: pressure in Pa and leaf fluxes
in umol m-2 s-1. Enable ``jax_enable_x64`` before importing this module when
comparing with FATES' real(r8) calculations.
"""

from __future__ import annotations

import jax.numpy as jnp


def _quadratic_roots(a, b, c):
    """FatesUtilsMod.QuadraticRootsSridharachary for real quadratic roots.

    The caller is responsible for providing a nonzero ``a`` and a nonnegative
    discriminant. These are the regimes used by the leaf routines below.
    """
    d = b * b - 4.0 * a * c
    sqrt_d = jnp.sqrt(jnp.maximum(d, 0.0))
    return (-b + sqrt_d) / (2.0 * a), (-b - sqrt_d) / (2.0 * a)


def saturation_specific_humidity(temp_k, pressure_pa):
    """FATES QSat: return specific humidity and saturation vapor pressure.

    The polynomial is clamped to the Fortran interval -75 to 100 C. At those
    bounds JAX's derivative is zero outside the valid interval.
    """
    td = jnp.clip(temp_k - 273.15, -75.0, 100.0)
    water = (
        6.11213476
        + td
        * (
            0.444007856
            + td
            * (
                0.143064234e-1
                + td
                * (
                    0.264461437e-3
                    + td
                    * (
                        0.305903558e-5
                        + td
                        * (
                            0.196237241e-7
                            + td * (0.892344772e-10 + td * (-0.373208410e-12 + td * 0.209339997e-15))
                        )
                    )
                )
            )
        )
    )
    ice = (
        6.11123516
        + td
        * (
            0.503109514
            + td
            * (
                0.188369801e-1
                + td
                * (
                    0.420547422e-3
                    + td
                    * (
                        0.614396778e-5
                        + td
                        * (
                            0.602780717e-7
                            + td * (0.387940929e-9 + td * (0.149436277e-11 + td * 0.262655803e-14))
                        )
                    )
                )
            )
        )
    )
    es = 100.0 * jnp.where(td >= 0.0, water, ice)
    qs = 0.622 * es / (pressure_pa - 0.378 * es)
    return qs, es


def rubisco_c3(vcmax, ci_pa, oxygen_pa, compensation_pa, kc_pa, ko_pa):
    """FATES AgrossRubiscoC3."""
    return vcmax * jnp.maximum(ci_pa - compensation_pa, 0.0) / (
        ci_pa + kc_pa * (1.0 + oxygen_pa / ko_pa)
    )


def electron_transport_fvcb(absorbed_par, jmax, nonphotosynthetic_fraction):
    """FATES GetJe_FvCB, with its smaller quadratic root."""
    jpar = absorbed_par * 0.5 * (1.0 - nonphotosynthetic_fraction)
    a, b, c = 0.7, -(jpar + jmax), jpar * jmax
    r1, r2 = _quadratic_roots(a, b, c)
    return jnp.minimum(r1, r2)


def electron_transport_jb(absorbed_par, jmax, nonphotosynthetic_fraction):
    """FATES GetJe_JB (Johnson-Berry 2021 option).

    FATES evaluates the FvCB rate at the supplied PAR when computing cb6fmax,
    despite the nearby comment naming a fixed saturating irradiance. This
    implementation follows the executable expression in the checked-out source.
    """
    phi = (1.0 - nonphotosynthetic_fraction) * 0.5
    jsat = electron_transport_fvcb(absorbed_par, jmax, nonphotosynthetic_fraction)
    qsat = 1530.0
    cb6fmax = qsat * jsat / (qsat - jsat / phi)
    return absorbed_par * cb6fmax / (cb6fmax / phi + absorbed_par)


def rubp_c3(absorbed_par, jmax, nonphotosynthetic_fraction, ci_pa, compensation_pa, *, model="fvcb"):
    """FATES AgrossRuBPC3 with the selected electron transport option."""
    if model == "fvcb":
        je = electron_transport_fvcb(absorbed_par, jmax, nonphotosynthetic_fraction)
    elif model == "jb":
        je = electron_transport_jb(absorbed_par, jmax, nonphotosynthetic_fraction)
    else:
        raise ValueError(f"unsupported electron transport model: {model}")
    return je * jnp.maximum(ci_pa - compensation_pa, 0.0) / (
        4.0 * ci_pa + 8.0 * compensation_pa
    )


def rubp_c4(absorbed_par):
    """FATES AgrossRuBPC4."""
    return 0.05 * absorbed_par


def pep_c4(ci_pa, kp, pressure_pa):
    """FATES AgrossPEPC4."""
    return kp * jnp.maximum(ci_pa, 0.0) / pressure_pa


def constrained_vapor_pressure(vapor_pa, saturation_pa):
    """FATES GetConstrainedVPress."""
    return jnp.minimum(jnp.maximum(vapor_pa, 0.05 * saturation_pa), saturation_pa)


def velocity_to_molar_conductance(pressure_pa, temperature_k):
    """FATES ``VeloToMolarCF`` in umol/m3; multiply m/s by this factor."""
    return pressure_pa / (8314.4598 * temperature_k) * 1.0e9


def leaf_humidity_stomatal_resistance(
    leaf_water_potential_mpa,
    humidity_scaler,
    leaf_temperature_k,
    canopy_vapor_pa,
    canopy_pressure_pa,
    boundary_resistance_s_m,
    stomatal_conductance_m_s,
    leaf_saturation_pa,
):
    """FATES ``LeafHumidityStomaResis`` for the plant-hydraulics option.

    The PFT index in the Fortran signature is used only for error logging.
    The caller must provide positive pressure, conductance and saturation.
    Negative returned resistance is invalid in FATES and must be rejected.
    """
    lwp_star = jnp.where(
        leaf_water_potential_mpa < 0.0,
        jnp.exp(
            humidity_scaler * leaf_water_potential_mpa * 18.0
            / (8.3144598 * leaf_temperature_k)
        ),
        1.0,
    )
    ceair = constrained_vapor_pressure(canopy_vapor_pa, leaf_saturation_pa)
    q_air = 0.622 * ceair / (canopy_pressure_pa - 0.378 * ceair)
    q_sat = 0.622 * leaf_saturation_pa / (canopy_pressure_pa - 0.378 * leaf_saturation_pa)
    q_adj = q_sat * lwp_star
    resistance = (q_sat - q_air) * (
        1.0 / stomatal_conductance_m_s + boundary_resistance_s_m
    ) / (q_adj - q_air) - boundary_resistance_s_m
    return jnp.where(q_adj < q_air, 2.0e8, resistance)


def stomatal_conductance_ball_berry(
    assimilation_for_stomata,
    net_assimilation,
    saturation_pa,
    vapor_pa,
    intercept,
    slope,
    leaf_co2_pa,
    pressure_pa,
    boundary_conductance,
):
    """FATES StomatalCondBallBerry, including its net-assimilation c term.

    Inputs must have positive pressure, saturation, leaf CO2 and boundary
    conductance. The default FATES ``bb_agsfix_bypass`` is true.
    """
    ceair = constrained_vapor_pressure(vapor_pa, saturation_pa)
    a = leaf_co2_pa
    b = leaf_co2_pa * (boundary_conductance - intercept) - slope * assimilation_for_stomata * pressure_pa
    c = -boundary_conductance * (
        leaf_co2_pa * intercept + slope * net_assimilation * pressure_pa * ceair / saturation_pa
    )
    r1, r2 = _quadratic_roots(a, b, c)
    return jnp.where(
        (assimilation_for_stomata <= 1.0e-30) | (slope < 0.01),
        intercept,
        jnp.maximum(r1, r2),
    )


def stomatal_conductance_medlyn(
    net_assimilation,
    saturation_pa,
    vapor_pa,
    intercept,
    slope,
    stress_factor,
    leaf_co2_pa,
    pressure_pa,
    boundary_conductance,
):
    """FATES StomatalCondMedlyn for positive pressure and conductance."""
    vpd_kpa = jnp.maximum(saturation_pa - vapor_pa, 50.0) * 1.0e-3
    term = stress_factor * 1.6 * net_assimilation / (leaf_co2_pa / pressure_pa)
    b = -(2.0 * (intercept + term) + (slope * term) ** 2 / (boundary_conductance * vpd_kpa))
    c = intercept**2 + (2.0 * intercept + term * (1.0 - slope**2 / vpd_kpa)) * term
    r1, r2 = _quadratic_roots(1.0, b, c)
    return jnp.where(
        (net_assimilation <= 0.001) | (stress_factor < 0.01),
        intercept,
        jnp.where(
            slope < 0.01,
            intercept + 1.6 * net_assimilation / (leaf_co2_pa / pressure_pa),
            jnp.maximum(r1, r2),
        ),
    )
