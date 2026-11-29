import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import json
import pytest

from gpu_ctsm.photosynthesis import LeafInputs, ci_balance, solve_c3_ball_berry, solve_leaf
from gpu_ctsm.reference import compare_fixture


def leaf_inputs(par=900.0, vcmax=90.0):
    return LeafInputs(
        par=par,
        vcmax=vcmax,
        jmax=150.0,
        lmr=1.0,
        fnps=0.1,
        gs0=100.0,
        gs1=9.0,
        gb=1.0e6,
        pressure=101325.0,
        co2=40.0,
        oxygen=21000.0,
        vapor=1000.0,
        leaf_temperature=298.15,
        co2_cpoint=4.0,
        kc=40.0,
        ko=30000.0,
    )


def test_respiration_at_minimum_conductance_brackets_the_ci_root():
    inputs = leaf_inputs(par=174.62519406, vcmax=0.)._replace(
        lmr=.3806603, gs0=.20785606, gb=818708.9601302,
        pressure=100633.7578125, co2=36.93258912, gs1=8.,
        jmax=107.55736694, oxygen=21032.45538281, vapor=3285.28702314,
        leaf_temperature=298.82475281, co2_cpoint=4.45292028,
        kc=43.80392804, ko=28960.39150403, kp=-9999., gs2=1.,
        veg_esat=3298.95762282)
    out = jax.jit(solve_leaf)(inputs)
    expected = inputs.co2 + inputs.lmr * inputs.pressure * (
        1.4 / inputs.gb + 1.6 / inputs.gs0)
    assert expected > 2000.
    assert out.converged
    np.testing.assert_allclose(out.ci, expected, atol=1e-8, rtol=0.)
    # Pinned FATES LeafLayerPhotosynthesis for these same leaf inputs.
    np.testing.assert_allclose(out.ci, 294912.41477728263, atol=1e-8, rtol=0.)
    np.testing.assert_array_equal(out.gross, 0.)
    np.testing.assert_array_equal(out.net, -inputs.lmr)
    np.testing.assert_array_equal(out.stomatal_conductance, inputs.gs0)
    assert abs(out.residual_pa) < 1e-6


def test_ci_solution_and_implicit_gradient():
    inputs = leaf_inputs()
    out = jax.jit(solve_c3_ball_berry)(inputs)
    assert bool(out.converged)
    assert 0 < float(out.ci) < 40
    assert float(out.gross) > float(out.net) > 0
    np.testing.assert_allclose(ci_balance(out.ci, inputs)[0], 0.0, atol=1e-8)
    gradient = jax.grad(lambda v: solve_c3_ball_berry(leaf_inputs(vcmax=v)).net)(90.0)
    eps = 1e-3
    fd = (
        solve_c3_ball_berry(leaf_inputs(vcmax=90.0 + eps)).net
        - solve_c3_ball_berry(leaf_inputs(vcmax=90.0 - eps)).net
    ) / (2 * eps)
    np.testing.assert_allclose(gradient, fd, rtol=1e-5, atol=1e-8)


def test_batched_leaf_and_dark_branch():
    inputs = leaf_inputs(par=jnp.array([900.0, 700.0, 0.0]))
    out = jax.jit(solve_c3_ball_berry)(inputs)
    assert np.all(np.asarray(out.converged))
    np.testing.assert_allclose(out.gross[2], 0.0)
    np.testing.assert_allclose(out.net[2], -1.0)
    np.testing.assert_allclose(out.stomatal_conductance[2], 100.0)


def test_solver_reference_fixture(tmp_path):
    inputs = leaf_inputs()
    expected = solve_c3_ball_berry(inputs)
    case = {
        "function": "solve_c3_ball_berry",
        "inputs": dict(zip(LeafInputs._fields, inputs)),
        "expected": {"gross": float(expected.gross), "net": float(expected.net), "ci": float(expected.ci)},
    }
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"cases": [case]}))
    assert compare_fixture(path) == []


@pytest.mark.parametrize(
    "pathway,stomatal,assimilation,transport",
    [
        ("c3", "medlyn", "net", "fvcb"),
        ("c3", "ball_berry", "gross", "fvcb"),
        ("c3", "ball_berry", "net", "jb"),
        ("c4", "ball_berry", "net", "fvcb"),
        ("c4", "medlyn", "net", "fvcb"),
    ],
)
def test_supported_leaf_options(pathway, stomatal, assimilation, transport):
    inputs = leaf_inputs()._replace(kp=20000.0, gs2=1.0)
    options = dict(
        pathway=pathway, stomatal=stomatal,
        assimilation=assimilation, electron_transport=transport,
    )
    solve = jax.jit(lambda x: solve_leaf(x, **options))
    out = solve(inputs)
    assert bool(out.converged)
    assert np.isfinite(float(out.net))
    assert 0.0 < float(out.ci) < 2000.0
    assert 0.0 <= float(out.c13_discrimination) <= 27.0
    np.testing.assert_allclose(ci_balance(out.ci, inputs, **options)[0], 0.0, atol=1e-6)
    eps = 1e-3
    grad = jax.grad(lambda v: solve_leaf(inputs._replace(vcmax=v), **options).net)(90.0)
    fd = (
        solve_leaf(inputs._replace(vcmax=90.0 + eps), **options).net
        - solve_leaf(inputs._replace(vcmax=90.0 - eps), **options).net
    ) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-6)


def test_invalid_stomatal_combination_rejected():
    with pytest.raises(ValueError, match="unsupported stomatal assimilation"):
        solve_leaf(leaf_inputs(), stomatal="medlyn", assimilation="gross")
