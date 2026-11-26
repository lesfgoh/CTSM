import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.biogeophys.phase_change import enthalpy
from test_fractional_land import STATE,SURFACES,advance

LAYERED=STATE._replace(snow=SnowLayers(jnp.array([6.,6.,0.]),
    enthalpy(jnp.array([268.,270.,273.15]),0.,jnp.array([6.,6.,0.])),jnp.array([.018,.018,0.])))


def test_layer_solar_and_underlying_soil_enter_fractional_land_once():
    # Local depths .045 m per layer preserve two thermal nodes after remapping.
    profile=jnp.array([6.,8.,0.,6.])
    solve=jax.jit(lambda p:advance(LAYERED,snow_layer_absorption=p))
    out=solve(profile)
    assert out.valid
    assert abs(out.energy_residual)<1e-4
    assert abs(out.water.water_residual)<1e-8
    top=solve(jnp.array([20.,0.,0.,0.]))
    assert top.valid
    assert out.state.soil.temperature[0]>top.state.soil.temperature[0]
    assert not solve(profile*1.1).valid
    # A normalized redistribution is differentiable through the coupled
    # surface-temperature roots, heat transport and soil enthalpy inversion.
    response=lambda fraction:advance(LAYERED,snow_layer_absorption=jnp.array([6.,14.*(1.-fraction),0.,14.*fraction])).state.soil.temperature[0]
    grad=jax.jit(jax.grad(response))(3./7.)
    eps=1e-4
    f=jax.jit(response)
    fd=(f(3./7.+eps)-f(3./7.-eps))/(2*eps)
    np.testing.assert_allclose(grad,fd,rtol=2e-4,atol=1e-7)


def test_table_snow_rt_to_layer_absorption_and_land_budget():
    from pathlib import Path
    import pytest
    from gpu_ctsm.io.snicar import read_snow_optics
    from gpu_ctsm.radiation.snow_radiation import snow_radiation,radiation_tables
    from gpu_ctsm.radiation.snow_absorption import snow_layer_shortwave
    path=Path(__file__).parents[1]/'data/model_reference/snicardata/snicar_optics_5bnd_c013122.nc'
    if not path.exists():pytest.skip('fetch pinned SNICAR assets')
    tables=radiation_tables(read_snow_optics(path,solar_spectrum='mid_latitude_winter',dust_optics='sahara'))
    def solve():
        active=jnp.array([True,True,False])
        rt=snow_radiation(jnp.array([100.,200.,jnp.nan]),jnp.array([0.,0.,jnp.nan]),
            jnp.array([6.,6.,jnp.nan]),jnp.zeros((3,8)),active,12.,jnp.array([[.17,.29],[.17,.29]]),
            .7,tables,minimum_radius=54.,shape='hexagonal_plate',bc_internal=True,dust_internal=False)
        direct=jnp.array([15.,15.]);diffuse=jnp.array([2.,2.])
        snow_absorbed=jnp.sum((1.-rt.albedo[0])*direct+(1.-rt.albedo[1])*diffuse)
        profile=snow_layer_shortwave(rt.absorption,rt.active,active,direct,diffuse,
            snow_absorbed,snow_absorbed,.09)
        surfaces=SURFACES._replace(absorbed_shortwave=SURFACES.absorbed_shortwave.at[1].set(snow_absorbed))
        out=advance(LAYERED,surfaces=surfaces,snow_layer_absorption=profile.current_absorbed)
        return rt,profile,out
    rt,profile,out=jax.jit(solve)()
    assert rt.valid&profile.valid&out.valid
    assert abs(out.energy_residual)<1e-4
    assert abs(out.water.water_residual)<1e-8
