import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.rates import (
    GS_MIN,
    RateParameters,
    canopy_gas_parameters,
    decay_coefficient_vcmax,
    leaf_biophysical_rates,
    maintenance_respiration_atkin,
    maintenance_respiration_ryan,
    low_storage_respiration_factor,
    temperature_activation,
    temperature_inhibition,
)
from gpu_ctsm.reference import compare_fixture


def parameters():
    return RateParameters(
        vcmaxha=65330.0, jmaxha=43540.0,
        vcmaxhd=149250.0, jmaxhd=152040.0,
        vcmaxse=485.0, jmaxse=495.0,
        stomatal_intercept=10000.0,
        ball_berry_slope=8.0, medlyn_slope=4.1,
    )


def rates(**options):
    return leaf_biophysical_rates(
        50.0, 83.5, 1e6, 0.8, 298.15, 0.9, 0.6,
        parameters(), **options,
    )


def test_temperature_rates_and_gas_parameters():
    np.testing.assert_allclose(temperature_activation(298.15, 65330.0), 1.0)
    np.testing.assert_allclose(temperature_inhibition(298.15, 149250.0, 485.0), 1.0)
    gas = canopy_gas_parameters(101325.0, 21000.0, 298.15)
    np.testing.assert_allclose(gas.kc, 404.9e-6 * 101325.0)
    np.testing.assert_allclose(gas.ko, 278.4e-3 * 101325.0)
    np.testing.assert_allclose(gas.co2_compensation, 0.5 * 21000 / (0.5 * .209 / 42.75e-6))
    grad = jax.grad(lambda t: canopy_gas_parameters(101325.0, 21000.0, t).kc)(298.15)
    assert np.isfinite(grad) and grad > 0


def test_biophysical_stress_switches_and_gradient():
    base = rates(assimilation_stress_model=0, stomatal_stress_model=0)
    np.testing.assert_allclose(base.vcmax, 50.0 * 0.8)
    np.testing.assert_allclose(base.jmax, 83.5 * 0.8)
    np.testing.assert_allclose(base.gs0, 10000.0)
    np.testing.assert_allclose(base.gs1, 8.0)
    stressed = rates(assimilation_stress_model=2, stomatal_stress_model=3)
    np.testing.assert_allclose(stressed.vcmax, base.vcmax * 0.6)
    np.testing.assert_allclose(stressed.jmax, base.jmax * 0.6)
    np.testing.assert_allclose(stressed.gs0, 6000.0)
    np.testing.assert_allclose(stressed.gs1, 4.8)
    assert float(stressed.gs2) == 1.0
    medlyn = rates(stomatal="medlyn", stomatal_stress_model=5)
    np.testing.assert_allclose(medlyn.gs0, 6000.0)
    np.testing.assert_allclose(medlyn.gs1, 4.1)
    np.testing.assert_allclose(medlyn.gs2, 0.6)
    grad = jax.grad(lambda b: leaf_biophysical_rates(
        50., 83.5, 1e6, .8, 298.15, .9, b, parameters(),
        assimilation_stress_model=2,
    ).vcmax)(0.6)
    np.testing.assert_allclose(grad, base.vcmax)


def test_c4_and_acclimation_and_intercept_floor():
    c4 = rates(pathway="c4", daylength_enabled=True)
    assert float(c4.vcmax) > 0
    assert float(c4.kp) > 0
    assert float(c4.jmax) > 0
    acclimated = rates(
        temperature_acclimation="kumarathunge",
        growth_temperature_k=298.15,
        home_temperature_k=295.15,
    )
    assert np.isfinite(float(acclimated.vcmax))
    assert np.isfinite(float(acclimated.jmax))
    tiny_intercept = parameters()._replace(stomatal_intercept=0.0)
    floored = leaf_biophysical_rates(
        50., 83.5, 1e6, .8, 298.15, .9, .6, tiny_intercept,
    )
    np.testing.assert_allclose(floored.gs0, GS_MIN)
    with pytest.raises(ValueError, match="growth and home"):
        rates(temperature_acclimation="kumarathunge")


def test_respiration_and_decay_gradients():
    ryan = maintenance_respiration_ryan(2.0, 0.8, 2.525e-6, 298.15)
    atkin = maintenance_respiration_atkin(2.0, 0.8, 1.75, 298.15, 293.15)
    assert float(ryan) > 0 and float(atkin) > 0
    assert np.isfinite(jax.grad(lambda t: maintenance_respiration_ryan(
        2.0, 0.8, 2.525e-6, t, pathway="c4"
    ))(298.15))
    assert np.isfinite(jax.grad(lambda t: maintenance_respiration_atkin(
        2.0, 0.8, 1.75, t, 293.15
    ))(298.15))
    coefficient = decay_coefficient_vcmax(jnp.array([40., 80.]), 0.01, 1.0)
    np.testing.assert_allclose(coefficient, np.exp(np.array([40., 80.]) * 0.01 - 1.0))


def test_low_storage_respiration_curve():
    np.testing.assert_allclose(low_storage_respiration_factor(0.4, 1.0, 0.8), 0.2 + 0.8 * 0.4)
    np.testing.assert_allclose(low_storage_respiration_factor(1.0, 0.5, 0.8), 1.0)
    value = low_storage_respiration_factor(0.4, 0.5, 0.8)
    assert 0.2 < float(value) < 1.0
    assert np.isfinite(jax.grad(lambda frac: low_storage_respiration_factor(frac, 0.5, 0.8))(0.4))


def test_rate_fixture_mapping(tmp_path):
    p = parameters()
    case = {
        "function": "leaf_biophysical_rates",
        "inputs": {
            "vcmax25top": 50.0,
            "jmax25top": 83.5,
            "kp25": 1e6,
            "nitrogen_scaler": 0.8,
            "leaf_temperature_k": 298.15,
            "daylength_factor": 0.9,
            "btran": 0.6,
            "params": dict(zip(RateParameters._fields, p)),
        },
        "expected": {"vcmax": float(rates().vcmax), "gs0": float(rates().gs0)},
    }
    fixture = tmp_path / "reference.json"
    fixture.write_text(json.dumps({"cases": [case]}))
    assert compare_fixture(fixture) == []
