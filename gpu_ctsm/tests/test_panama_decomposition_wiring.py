"""Focused regression for source decomposition wiring in the Panama replay.

The production example previously passed a uniform surface profile and unit
temperature/moisture scalars to the daily FATES litter path. Source order
computes the HLM pair in ``EcosystemDynamicsPreDrainage`` before
``HydrologyDrainage``; FATES later reads the stored pair. These checks pin the
source producers and require the pre-drainage snapshot, using distinct
pre/post-drainage soil so a post-drainage recomputation fails.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import panama_replay

from gpu_ctsm.biogeochem.decomposition_scalars import (
    DecompositionScalarParameters,
    decomposition_soil_potential,
    surface_decomposition_profile,
    vertical_decomposition_scalars,
)
from gpu_ctsm.biogeophys.soil_grid import SoilGrid
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics
from gpu_ctsm.driver.soil_bgc_flux import soil_litter_boundary
from gpu_ctsm.state.litter import FragmentingLitter
from gpu_ctsm.state.soil import SoilState


THICKNESS = jnp.array([.02, .04, .10, .20])
LAYERS = THICKNESS.size
DEPTH = jnp.cumsum(THICKNESS) - .5 * THICKNESS
PARAMETERS = DecompositionScalarParameters(
    q10=jnp.array(1.5), frozen_q10=jnp.array(1.5),
    minimum_potential=jnp.array(-2.), maximum_potential=jnp.array(-.002),
    depth_efolding=jnp.array(10.), minimum_oxygen=jnp.array(.2),
    normalization_temperature=jnp.array(15.))


def physical_state(temperature, liquid):
    temperature = jnp.asarray(temperature, dtype=jnp.float64)
    liquid = jnp.asarray(liquid, dtype=jnp.float64)
    return SoilState(temperature, liquid, jnp.zeros_like(liquid))


def bindings():
    hydraulics = SoilHydraulics(
        porosity=jnp.full(LAYERS, .45), saturated_conductivity=jnp.full(LAYERS, .1),
        saturated_suction=jnp.full(LAYERS, 100.), exponent=jnp.full(LAYERS, 4.))
    grid = SoilGrid(DEPTH, jnp.concatenate((jnp.zeros(1), jnp.cumsum(THICKNESS))),
                    THICKNESS, jnp.array(True))
    defaults = SimpleNamespace(reactions=SimpleNamespace(scalars=PARAMETERS))
    settings = SimpleNamespace(decomposition_layers=LAYERS)
    return hydraulics, grid, defaults, settings


def prepared(pre, post=None):
    """Record endpoint carrying both source snapshots as the runner does."""
    post = pre if post is None else post
    water = SimpleNamespace(pre_drainage=SimpleNamespace(soil=pre),
                            state=SimpleNamespace(soil=post))
    interval = SimpleNamespace(
        endpoint=SimpleNamespace(water=water),
        state=SimpleNamespace(land=SimpleNamespace(soil=post)))
    return SimpleNamespace(interval=interval)


def fragmented():
    return FragmentingLitter(
        above_wood=jnp.zeros((1, 4)), below_wood=jnp.zeros((1, 4, LAYERS)),
        leaf=jnp.zeros((1, 3)), root=jnp.zeros((1, 3, LAYERS)))


def kernels(temperature, liquid, hydraulics):
    potential = decomposition_soil_potential(
        liquid, THICKNESS, hydraulics.porosity, hydraulics.saturated_suction,
        hydraulics.exponent)
    return vertical_decomposition_scalars(
        temperature, potential.value, DEPTH, PARAMETERS)


def test_surface_profile_matches_fates_boundary():
    profile = surface_decomposition_profile(THICKNESS)
    assert profile.valid
    np.testing.assert_allclose(jnp.sum(profile.value), 1., rtol=1e-13)
    assert not np.allclose(profile.value, 1. / LAYERS)
    # The regular litter boundary already owns the authoritative profile.
    boundary = soil_litter_boundary(
        fragmented(), jnp.ones(1), THICKNESS, jnp.arange(LAYERS), LAYERS, .7, .3)
    np.testing.assert_allclose(profile.value, boundary.surface_profile, rtol=1e-13)


def test_scalars_come_from_pre_drainage_not_post_drainage():
    pre_temperature = jnp.array([272., 280., 290., 300.])
    pre_liquid = jnp.array([0., 5., 20., 50.])
    # Distinct post-drainage column: warm and near-saturated everywhere.
    post_temperature = jnp.array([300., 300., 300., 300.])
    post_liquid = jnp.array([100., 100., 100., 100.])
    soil_pre = physical_state(pre_temperature, pre_liquid)
    soil_post = physical_state(post_temperature, post_liquid)
    hydraulics, grid, defaults, settings = bindings()
    inputs = panama_replay.daily_decomposition_inputs(
        prepared(soil_pre, soil_post),
        SimpleNamespace(hydraulics=hydraulics), grid, defaults, settings)

    before = kernels(pre_temperature, pre_liquid, hydraulics)
    after = kernels(post_temperature, post_liquid, hydraulics)
    assert inputs.valid
    # Exact equality with the actual source producer on the pre-drainage state.
    np.testing.assert_allclose(inputs.temperature_scalar, before.temperature, rtol=1e-13)
    np.testing.assert_allclose(inputs.moisture_scalar, before.moisture, rtol=1e-13)
    # The states are distinguishable, and a post-drainage recomputation would
    # not reproduce these values.
    assert not np.allclose(before.moisture, after.moisture)
    assert not np.allclose(before.temperature, after.temperature)
    assert not np.allclose(inputs.moisture_scalar, after.moisture)
    assert not np.allclose(inputs.temperature_scalar, after.temperature)
    # Frozen/dry top layer retains the source zero moisture response; neither
    # scalar is a unit placeholder.
    assert inputs.moisture_scalar[0] == 0.
    assert jnp.all(inputs.moisture_scalar >= 0.) & jnp.all(inputs.moisture_scalar <= 1.)
    assert not np.allclose(inputs.temperature_scalar, 1.)
    assert not np.allclose(inputs.moisture_scalar, 1.)


def test_invalid_state_rejects_rather_than_filling_placeholders():
    good = physical_state(jnp.array([272., 280., 290., 300.]),
                          jnp.array([0., 5., 20., 50.]))
    bad = physical_state(jnp.array([0., 280., 290., 300.]),
                         jnp.array([0., 5., 20., 50.]))
    hydraulics, grid, defaults, settings = bindings()
    rejected = panama_replay.daily_decomposition_inputs(
        prepared(bad, good), SimpleNamespace(hydraulics=hydraulics), grid,
        defaults, settings)
    assert not rejected.valid

    missing = SimpleNamespace(interval=SimpleNamespace(
        endpoint=SimpleNamespace(water=SimpleNamespace(pre_drainage=None)),
        state=SimpleNamespace(land=SimpleNamespace(soil=good))))
    with pytest.raises(ValueError, match="pre-drainage"):
        panama_replay.daily_decomposition_inputs(
            missing, SimpleNamespace(hydraulics=hydraulics), grid,
            defaults, settings)


def test_production_example_uses_stored_pre_drainage_pair():
    source = Path(panama_replay.__file__).read_text()
    assert "jnp.ones(decomp) / decomp" not in source
    assert "temperature_scalar=jnp.ones" not in source
    assert "moisture_scalar=jnp.ones" not in source
    assert "pre_drainage" in source
    assert "return pre.soil" in source
    assert "day.valid & decomposition.valid" in source
    assert '"input_state": "accepted_pre_drainage_soil"' in source

    inputs = SimpleNamespace(
        config=SimpleNamespace(
            member_index=0, clock_basis="model_time",
            night_shortwave="preserve",
            cold_start=SimpleNamespace(state_archived=False, source="reconstructed",
                                       assumptions=()),
            longwave=SimpleNamespace(policy="constant", constant_wm2=0.),
            provisional={}),
        parameters=SimpleNamespace(selection_basis="explicit", history_mapping="explicit",
                                   ctsm_mapping="explicit"))
    settings = SimpleNamespace(
        soil_groups=(1,), pft_groups=("early",), source_pfts=("p",),
        fmax_column=21, site_area=1., patch_capacity=1, aquifer_temperature=274.)
    args = SimpleNamespace(native_treefall=True)
    daily = panama_replay.provisional_inputs(inputs, settings, args)["daily_and_soil_gas"]
    assert "uniform" not in daily["surface_profile"].lower()
    assert "pre-drainage" in daily["temperature_scalar"]
    assert "pre-drainage" in daily["moisture_scalar"]
    assert "post-drainage" not in daily["decomposition_scalar_state"]
    assert daily["temperature_scalar"] != "one"
    assert daily["moisture_scalar"] != "one"
    assert "soilpsi" in daily["moisture_scalar"]
    assert "Q10" in daily["temperature_scalar"]
