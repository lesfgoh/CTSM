"""Focused CPU/FP64 tests for the pinned CTSM natural-soil cold start.

Expected masses are hand-derived from the native source:

* ``TemperatureType.F90:785`` sets natural-vegetation soil to 272 K.
* ``WaterStateType.F90:413-479`` sets volumetric water, caps it at porosity,
  and stores ``dz*denice*vol`` as ice at ``t <= TKFRZ`` (liquid otherwise).
* ``WaterStateType.F90:546-547`` sets ``wa_col = baseline*ratio``.

Run with ``.venv/bin/python -m pytest`` (PYTHONPATH and CPU JAX are set by the
harness).
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.driver.cheng_cold_soil import (
    NATIVE_SOIL_TEMPERATURE,
    NATURAL_VEGETATION,
    SHR_CONST_TKFRZ,
    ColdStartSoil,
    cold_start_soil,
)

assert jax.config.jax_enable_x64


def _grid(interfaces):
    return grid_from_interfaces(jnp.asarray(interfaces, dtype=jnp.float64))


def _kwargs(**overrides):
    values = dict(
        nlevsoi=4,
        use_bedrock=False,
        use_fates=True,
        ratio=1.0,
        landunit=NATURAL_VEGETATION,
        use_aquifer_layer=False,
        aquifer_water_baseline=4000.0,
        aquifer_temperature=285.0,
        water_table_depth=2.5,
    )
    values.update(overrides)
    return values


# dz = [0.10, 0.25, 0.45, 0.60] m, FATES vol = [0.300, 0.3375, 0.375, 0.4125].
_INTERFACES = jnp.asarray([0.0, 0.1, 0.35, 0.8, 1.4], dtype=jnp.float64)
_WATSAT = jnp.asarray([0.40, 0.45, 0.50, 0.55], dtype=jnp.float64)
_DZ = np.array([0.10, 0.25, 0.45, 0.60])
_FATES_VOL = np.array([0.300, 0.3375, 0.375, 0.4125])
_ICE_MASS = _DZ * 917.0 * _FATES_VOL  # [27.51, 77.371875, 154.74375, 226.9575]
_LIQUID_MASS = _DZ * 1000.0 * _FATES_VOL


def test_default_272k_freezes_all_layers_with_native_ice_masses():
    """Omitted temperature is the native 272 K default; soil ice is present."""
    result = cold_start_soil(_grid(_INTERFACES), _WATSAT, **_kwargs(nlevsoi=4))

    assert isinstance(result, ColdStartSoil)
    np.testing.assert_array_equal(
        np.asarray(result.soil.temperature), np.full(4, NATIVE_SOIL_TEMPERATURE)
    )
    np.testing.assert_array_equal(np.asarray(result.soil.liquid), np.zeros(4))
    np.testing.assert_allclose(
        np.asarray(result.soil.ice), _ICE_MASS, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(float(result.total_water), 486.583125, rtol=0, atol=1e-12)
    assert bool(result.valid)
    assert result.nbedrock == 4
    # The source non-aquifer branch: wa_col is explicit baseline * ratio.
    np.testing.assert_allclose(float(result.aquifer.water), 4000.0, rtol=0, atol=0)


def test_mixed_profile_uses_source_phase_split_per_layer():
    """t <= TKFRZ is ice; warmer layers hold liquid; both coexist in one column."""
    temperature = jnp.asarray([272.0, 273.15, 280.0, 283.0], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(_INTERFACES), _WATSAT, temperature, **_kwargs(nlevsoi=4)
    )

    expected_ice = np.array([_ICE_MASS[0], _ICE_MASS[1], 0.0, 0.0])
    expected_liquid = np.array([0.0, 0.0, _LIQUID_MASS[2], _LIQUID_MASS[3]])
    np.testing.assert_allclose(np.asarray(result.soil.ice), expected_ice, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(result.soil.liquid), expected_liquid, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(result.soil.temperature), np.asarray(temperature), rtol=0, atol=0
    )
    np.testing.assert_allclose(float(result.total_water), 521.131875, rtol=0, atol=1e-12)
    assert bool(result.valid)


def test_exact_freezing_boundary_is_ice_but_next_float_is_liquid():
    """The native test is <= SHR_CONST_TKFRZ, so 273.15 K is frozen."""
    assert SHR_CONST_TKFRZ == 273.15
    above = np.nextafter(np.float64(SHR_CONST_TKFRZ), np.float64(np.inf))
    interfaces = jnp.asarray([0.0, 0.1, 0.3], dtype=jnp.float64)  # dz = [0.1, 0.2]
    temperature = jnp.asarray([SHR_CONST_TKFRZ, above], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(interfaces),
        jnp.full(2, 0.4, dtype=jnp.float64),
        temperature,
        **_kwargs(nlevsoi=2),
    )

    # FATES vol = 0.75*0.4 = 0.3 in both layers.
    np.testing.assert_allclose(
        np.asarray(result.soil.ice), np.array([27.51, 0.0]), rtol=0, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(result.soil.liquid), np.array([0.0, 60.0]), rtol=0, atol=1e-13
    )


def test_explicit_warm_temperature_uses_liquid_and_porosity_cap():
    """Non-FATES starts at 0.15*ratio, then caps at watsat*ratio."""
    interfaces = jnp.asarray([0.0, 0.05, 0.35, 1.05], dtype=jnp.float64)
    # dz = [0.05, 0.30, 0.70] m
    watsat = jnp.asarray([0.40, 0.25, 0.10], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(interfaces),
        watsat,
        280.0,
        **_kwargs(nlevsoi=3, use_fates=False, ratio=2.0),
    )

    # Uncupped water is 0.15*2 = 0.30; cap is watsat*2:
    # [min(0.30, 0.80), min(0.30, 0.50), min(0.30, 0.20)] = [0.30, 0.30, 0.20].
    expected_vol = np.array([0.30, 0.30, 0.20])
    expected_liquid = np.array([15.0, 90.0, 140.0])
    np.testing.assert_allclose(
        np.asarray(result.volumetric_water), expected_vol, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(result.soil.liquid), expected_liquid, rtol=0, atol=1e-13
    )
    np.testing.assert_array_equal(np.asarray(result.soil.ice), np.zeros(3))
    np.testing.assert_allclose(float(result.total_water), 245.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(result.aquifer.water), 8000.0, rtol=0, atol=0)


@pytest.mark.parametrize(
    "nlevsoi,use_bedrock,nbedrock,expected_nbedrock",
    [
        (2, False, 1, 2),  # no bedrock flag: nbedrock = nlevsoi
        (2, True, 9, 2),   # source clamps to nlevsoi
        (3, True, 2, 2),   # ordinary bedrock index
    ],
)
def test_effective_bedrock_selection(nlevsoi, use_bedrock, nbedrock, expected_nbedrock):
    interfaces = jnp.asarray([0.0, 0.2, 0.5, 1.0], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(interfaces),
        jnp.full(3, 0.4, dtype=jnp.float64),
        280.0,
        **_kwargs(nlevsoi=nlevsoi, use_bedrock=use_bedrock, nbedrock=nbedrock),
    )
    assert result.nbedrock == expected_nbedrock
    expected = np.arange(3) < expected_nbedrock
    dz = np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(
        np.asarray(result.soil.liquid),
        np.where(expected, dz * 1000.0 * 0.3, 0.0),
        rtol=0,
        atol=1e-13,
    )
    np.testing.assert_array_equal(np.asarray(result.soil.ice), np.zeros(3))


def test_total_water_preserves_mixed_native_masses_and_dry_bedrock():
    interfaces = jnp.asarray([0.0, 0.12, 0.2, 0.65, 1.0, 2.0], dtype=jnp.float64)
    dz = np.diff(np.asarray(interfaces))
    watsat = jnp.asarray([0.30, 0.42, 0.55, 0.61, 0.70], dtype=jnp.float64)
    temperature = jnp.asarray([272.0, 280.0, 273.15, 283.0, 281.0], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(interfaces),
        watsat,
        temperature,
        **_kwargs(nlevsoi=5, use_bedrock=True, nbedrock=4),
    )

    vol = 0.75 * np.asarray(watsat)
    vol[4] = 0.0  # j > nbedrock is dry bedrock
    frozen = np.asarray(temperature) <= SHR_CONST_TKFRZ
    independent = np.sum(np.where(frozen, dz * 917.0 * vol, dz * 1000.0 * vol))
    np.testing.assert_allclose(float(result.total_water), independent, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        float(jnp.sum(result.soil.liquid + result.soil.ice)),
        float(result.total_water),
        rtol=0,
        atol=0,
    )
    np.testing.assert_array_equal(np.asarray(result.volumetric_water)[4], 0.0)


def test_scalar_broadcast_leading_batch_axes_and_float64():
    interfaces = jnp.asarray([0.0, 0.1, 0.4, 1.0], dtype=jnp.float64)
    watsat = jnp.asarray([[0.4, 0.5, 0.6], [0.2, 0.3, 0.8]], dtype=jnp.float64)
    result = cold_start_soil(
        _grid(interfaces),
        watsat,
        280.0,
        **_kwargs(nlevsoi=2),
    )

    assert result.soil.liquid.shape == (2, 3)
    assert result.total_water.shape == (2,)
    np.testing.assert_array_equal(
        np.asarray(result.soil.liquid[..., 2]), np.zeros(2)
    )
    for array in (
        result.soil.temperature,
        result.soil.liquid,
        result.soil.ice,
        result.volumetric_water,
        result.total_water,
        result.aquifer.water,
        result.aquifer.water_table_depth,
        result.aquifer.temperature,
    ):
        assert array.dtype == jnp.float64


def test_aquifer_values_are_explicit_inputs_scaled_by_ratio():
    result = cold_start_soil(
        _grid(_INTERFACES),
        _WATSAT,
        **_kwargs(nlevsoi=4, ratio=1.5, aquifer_water_baseline=4000.0),
    )
    np.testing.assert_allclose(float(result.aquifer.water), 6000.0, rtol=0, atol=0)
    np.testing.assert_allclose(float(result.aquifer.water_table_depth), 2.5)
    np.testing.assert_allclose(float(result.aquifer.temperature), 285.0)


@pytest.mark.parametrize(
    "override,message",
    [
        ({"landunit": "crop"}, "natural-vegetation"),
        ({"use_aquifer_layer": True}, "diagnoses water_table_depth"),
        ({"ratio": 0.0}, "positive"),
        ({"aquifer_temperature": 270.0}, "must be >= 273.15"),
        ({"nlevsoi": 0}, "nlevsoi"),
        ({"use_bedrock": True, "nbedrock": None}, "nbedrock is required"),
    ],
)
def test_unsupported_scope_or_bad_configuration_raises(override, message):
    kwargs = _kwargs(nlevsoi=2)
    kwargs.update(override)
    with pytest.raises(ValueError, match=message):
        cold_start_soil(
            _grid(jnp.asarray([0.0, 0.1, 0.4], dtype=jnp.float64)),
            jnp.full(2, 0.4, dtype=jnp.float64),
            280.0,
            **kwargs,
        )



def test_native_aquifer_layer_initial_storage_and_depth():
    grid = _grid(jnp.asarray([0., .1, .4, 1.2], dtype=jnp.float64))
    settings = _kwargs(nlevsoi=2, aquifer_water_baseline=5000.)
    settings.update(use_aquifer_layer=True, water_table_depth=None)
    result = cold_start_soil(grid, jnp.full(3, .4), **settings)
    assert result.valid
    np.testing.assert_allclose(result.aquifer.water, 4000.)
    np.testing.assert_allclose(result.aquifer.water_table_depth, 5.4)
