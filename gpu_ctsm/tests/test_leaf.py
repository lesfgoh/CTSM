import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from gpu_ctsm import leaf
from gpu_ctsm.reference import compare_fixture


def test_qsat_and_temperature_gradient():
    q, es = leaf.saturation_specific_humidity(273.15, 101325.0)
    np.testing.assert_allclose(es, 611.213476, rtol=0, atol=1e-10)
    np.testing.assert_allclose(q, 0.622 * es / (101325.0 - 0.378 * es))
    grad = jax.grad(lambda t: leaf.saturation_specific_humidity(t, 101325.0)[1])(290.0)
    eps = 1e-3
    fd = (
        leaf.saturation_specific_humidity(290.0 + eps, 101325.0)[1]
        - leaf.saturation_specific_humidity(290.0 - eps, 101325.0)[1]
    ) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-8)


def test_rubisco_c3_gradient_and_batch_jit():
    ci = jnp.array([20.0, 30.0, 40.0])
    out = jax.jit(leaf.rubisco_c3)(80.0, ci, 21000.0, 4.0, 40.0, 30000.0)
    expected = 80.0 * (np.asarray(ci) - 4.0) / (np.asarray(ci) + 40.0 * (1 + 21000 / 30000))
    np.testing.assert_allclose(out, expected)
    g = jax.grad(lambda v: leaf.rubisco_c3(v, 30.0, 21000.0, 4.0, 40.0, 30000.0))(80.0)
    np.testing.assert_allclose(g, expected[1] / 80.0)


def test_electron_transport_limits_and_grad():
    assert float(leaf.electron_transport_fvcb(0.0, 100.0, 0.1)) == 0.0
    values = jax.jit(leaf.electron_transport_fvcb)(jnp.array([100., 500., 1000.]), 120.0, 0.1)
    assert np.all(np.diff(np.asarray(values)) > 0)
    g = jax.grad(lambda x: leaf.electron_transport_fvcb(x, 120.0, 0.1))(500.0)
    assert np.isfinite(g) and g > 0


def test_stomatal_branches_and_gradients():
    assert float(leaf.stomatal_conductance_ball_berry(0.0, 0.0, 2000.0, 1000.0, 100.0, 9.0, 35.0, 101325.0, 1e6)) == 100.0
    ball = lambda slope: leaf.stomatal_conductance_ball_berry(10.0, 10.0, 2000.0, 1000.0, 100.0, slope, 35.0, 101325.0, 1e6)
    assert np.isfinite(jax.grad(ball)(9.0))
    assert float(ball(9.0)) > 100.0
    med = lambda slope: leaf.stomatal_conductance_medlyn(10.0, 2000.0, 1000.0, 100.0, slope, 1.0, 35.0, 101325.0, 1e6)
    assert np.isfinite(jax.grad(med)(4.0))
    assert float(med(4.0)) > 100.0


def test_velocity_conversion_and_hydraulic_resistance():
    factor = leaf.velocity_to_molar_conductance(101325.0, 298.15)
    np.testing.assert_allclose(factor, 101325.0 / (8314.4598 * 298.15) * 1e9)
    resistance = lambda psi: leaf.leaf_humidity_stomatal_resistance(
        psi, 1.0, 298.15, 1000.0, 101325.0, 50.0, 0.005, 3169.216926264847
    )
    assert float(resistance(-1.0)) > float(resistance(0.0)) > 0.0
    assert np.isfinite(jax.grad(resistance)(-1.0))


def test_reference_fixture_pass_and_fail(tmp_path):
    path = tmp_path / "reference.json"
    case = {
        "function": "rubp_c4",
        "inputs": {"absorbed_par": [0.0, 100.0]},
        "expected": [0.0, 5.0],
    }
    path.write_text(json.dumps({"cases": [case]}))
    assert compare_fixture(path) == []
    case["expected"][1] = 6.0
    path.write_text(json.dumps({"cases": [case]}))
    assert len(compare_fixture(path)) == 1
