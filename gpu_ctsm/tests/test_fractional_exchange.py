import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.fractional_exchange import (
    GroundTiles,tile_boundary,fractional_ground_exchange,column_ground_exchange)
from gpu_ctsm.biogeophys.canopy_energy import solve_canopy_energy,canopy_exchange
from gpu_ctsm.biogeophys.soil_surface import ground_exchange
from test_land import INPUT,TRANSFER,Physiology,Patch

TILES=GroundTiles(jnp.array([.4,.3,.3]),jnp.array([295.,270.,278.]),
    jnp.array([.012,.003,.006]),jnp.array([.94,.99,.97]),
    jnp.array([20.,0.,0.]),jnp.array([.6,1.,1.]),jnp.array([100.,0.,0.]),
    jnp.array([1e-3,1e-5,1e-5]))


def solve(tiles=TILES):
    return solve_canopy_energy(INPUT._replace(ground_tiles=tiles),TRANSFER,
        lambda t,q:jnp.full_like(t,250.),298.)


def exchanges(out,tiles=TILES):
    return fractional_ground_exchange(tiles,jnp.array([50.,20.,30.]),out.temperature,
        out.exchange.mixed_air_temperature,out.canopy_humidity,TRANSFER,
        INPUT.incoming_longwave,INPUT.air_density,INPUT.canopy_emissivity,
        latent_heat=jnp.array([2.501e6,2.8347e6,2.501e6]))


def test_column_ground_exchange_preserves_tile_boundaries():
    canopy = solve()
    first = exchanges(canopy)
    second = exchanges(canopy._replace(temperature=canopy.temperature + 2.))
    unused = jax.tree.map(lambda x: jnp.full_like(x, False if x.dtype == bool else jnp.nan), first)
    patches = jax.tree.map(lambda *x: jnp.stack(x), first, second, unused)
    reduce = jax.jit(column_ground_exchange)
    out = reduce(patches, jnp.array([.75, .25, 0.]))
    assert out.valid
    for actual, a, b in zip(out.local[:-1], first.local[:-1], second.local[:-1]):
        np.testing.assert_allclose(actual, .75 * a + .25 * b)
    for actual, local in zip(out.total[:-1], out.local[:-1]):
        np.testing.assert_allclose(actual, jnp.sum(TILES.fraction * local))
    assert not reduce(patches, jnp.array([.75, .2, .05])).valid


def test_canopy_and_fractional_ground_air_water_heat_and_radiation():
    out=jax.jit(solve)()
    assert out.converged
    ground=exchanges(out)
    assert ground.valid
    # Surface + leaf sensible heat feeds the same canopy-air/atmosphere flux.
    np.testing.assert_allclose(out.exchange.sensible_heat+ground.total.sensible_heat,
        INPUT.air_density*1004.64/TRANSFER.heat_above*(out.exchange.mixed_air_temperature-INPUT.air_temperature),
        atol=1e-7,rtol=1e-10)
    np.testing.assert_allclose(out.exchange.evaporation+ground.total.evaporation,
        INPUT.air_density/TRANSFER.vapor_above*(out.canopy_humidity-INPUT.air_humidity),
        atol=1e-9,rtol=1e-8)
    boundary=tile_boundary(TILES,TRANSFER,out.canopy_humidity,INPUT.air_density)
    np.testing.assert_allclose(boundary.emissivity*boundary.radiative_temperature**4,
        jnp.sum(TILES.fraction*TILES.emissivity*TILES.temperature**4),rtol=1e-14)
    canopy_lw=0.
    for k in range(3):
        single=INPUT._replace(ground_temperature=TILES.temperature[k],ground_humidity=TILES.humidity[k],
            ground_emissivity=TILES.emissivity[k])
        canopy_lw=canopy_lw+TILES.fraction[k]*canopy_exchange(out.temperature,out.canopy_humidity,250.,single,TRANSFER).net_longwave
    np.testing.assert_allclose(out.exchange.net_longwave,canopy_lw,rtol=1e-13,atol=1e-10)
    expected=0.
    for k in range(3):
        local=ground_exchange(TILES.temperature[k],TILES.humidity[k],out.temperature,
            out.exchange.mixed_air_temperature,out.canopy_humidity,TRANSFER,
            jnp.array([50.,20.,30.])[k],INPUT.incoming_longwave,INPUT.air_density,
            INPUT.canopy_emissivity,TILES.emissivity[k],litter_resistance=TILES.litter_resistance[k],
            soil_beta=TILES.evaporation_beta[k],soil_resistance=TILES.vapor_resistance[k],
            evaporation_limit=TILES.evaporation_limit[k],latent_heat=jnp.array([2.501e6,2.8347e6,2.501e6])[k])
        expected=expected+TILES.fraction[k]*local.net_longwave
    np.testing.assert_allclose(ground.total.net_longwave,expected,rtol=1e-14)


def test_single_surface_limit_matches_original_canopy_root():
    x=INPUT
    tiles=GroundTiles(jnp.ones(1),jnp.array([x.ground_temperature]),jnp.array([x.ground_humidity]),
        jnp.array([x.ground_emissivity]),jnp.array([x.litter_resistance]),jnp.array([x.soil_evaporation_beta]),
        jnp.array([x.soil_vapor_resistance]))
    old=solve_canopy_energy(x,TRANSFER,lambda t,q:250.,298.)
    new=solve_canopy_energy(x._replace(ground_tiles=tiles),TRANSFER,lambda t,q:250.,298.)
    assert old.converged and new.converged
    np.testing.assert_allclose([new.temperature,new.canopy_humidity],[old.temperature,old.canopy_humidity],atol=1e-10)


def test_tile_supply_dew_masking_batches_and_implicit_gradient():
    # Zero-area payloads can be unavailable without invalidating the canopy.
    inactive=TILES._replace(fraction=jnp.array([1.,0.,0.]),
        temperature=jnp.array([295.,jnp.nan,jnp.nan]),humidity=jnp.array([.012,jnp.nan,jnp.nan]))
    assert jax.jit(solve)(inactive).converged
    def loss(t):
        return solve(TILES._replace(temperature=TILES.temperature.at[0].set(t))).temperature
    eps=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(295.),(loss(295.+eps)-loss(295.-eps))/(2*eps),rtol=1e-5)
    batch=jax.tree.map(lambda x:None if x is None else jnp.stack((jnp.asarray(x),jnp.asarray(x))),TILES,
        is_leaf=lambda x:x is None)
    out=jax.jit(solve)(batch)
    assert np.all(out.converged) and out.temperature.shape==(2,)
    g=exchanges(out,batch)
    assert np.all(g.valid) and g.local.evaporation.shape==(2,3)
    assert not solve(TILES._replace(fraction=jnp.array([.4,.3,.4]))).converged


def test_individual_tile_supply_cap_and_unrestricted_dew():
    capped=TILES._replace(humidity=jnp.array([.03,.03,.03]))
    out=jax.jit(solve)(capped)
    assert out.converged
    ground=exchanges(out,capped)
    assert ground.valid
    np.testing.assert_allclose(ground.local.evaporation[1:],capped.evaporation_limit[1:],rtol=1e-8,atol=1e-12)
    dew=TILES._replace(humidity=jnp.zeros(3),evaporation_limit=jnp.zeros(3))
    cold=jax.jit(solve)(dew)
    assert cold.converged
    flux=exchanges(cold,dew)
    assert np.all(flux.local.evaporation<0.)  # a positive supply cap does not cap deposition


def test_fractional_canopy_with_atmospheric_stability():
    from gpu_ctsm.driver.surface_canopy import solve_surface_canopy
    from gpu_ctsm.biogeophys.surface_layer import roughness_zeng_wang
    from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters
    geometry=roughness_zeng_wang(1.5,.3,13.,2.,.01,30.,30.,30.,height_reference='host_offset')
    x=INPUT._replace(ground_tiles=TILES)
    out=jax.jit(lambda:solve_surface_canopy(x,geometry,3.,298.,.04,20.,.01,
        AerodynamicParameters(.01,13.,.45,.004),lambda t,q,rb:Physiology(Patch(250.),True),298.,warm_start=True))()
    assert out.valid
    ground=fractional_ground_exchange(TILES,jnp.array([50.,20.,30.]),out.energy.temperature,
        out.canopy_air_temperature,out.energy.canopy_humidity,out.transfer,x.incoming_longwave,x.air_density,x.canopy_emissivity)
    assert ground.valid
    np.testing.assert_allclose(out.energy.exchange.evaporation+ground.total.evaporation,
        x.air_density/out.transfer.vapor_above*(out.energy.canopy_humidity-x.air_humidity),
        atol=1e-9,rtol=1e-7)


def test_land_rejects_fractional_exchange_without_matching_store_advance():
    import pytest
    from test_land import advance
    with pytest.raises(ValueError,match='fractional storage'):
        advance(x=INPUT._replace(ground_tiles=TILES))
