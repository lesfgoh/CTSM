import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.canopy_hydrology import intercept_precipitation
from gpu_ctsm.biogeophys.fractional_exchange import CanopyMosaic
from gpu_ctsm.driver.fractional_land import fractional_land_step
from test_fractional_land import STATE,SURFACES,advance
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

BARE=TRANSFER._replace(heat_below=80.,vapor_below=90.)


def mosaic_step(fraction=.4,state=STATE):
    f=jnp.asarray(fraction)
    bare=jnp.array([80.,40.,60.])
    sw=jnp.sum(SURFACES.fraction*(f*SURFACES.absorbed_shortwave+(1.-f)*bare))
    return fractional_land_step(GRID,state,HYDRAULICS,THERMAL,FORCING._replace(ground_shortwave=sw),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,SURFACES,
        phase_change_model=None,mosaic=CanopyMosaic(f,BARE,bare))


def test_interception_local_and_column_area_conversion_and_tangent():
    f=.4;s=STATE.canopy
    out=intercept_precipitation(s,.001,.0002,275.,3.,1.5,.3,1800.,INTERCEPTION,canopy_fraction=f)
    local=intercept_precipitation(s._replace(liquid=s.liquid/f,snow=s.snow/f),.001,.0002,275.,3.,1.5,.3,1800.,INTERCEPTION)
    assert out.valid and local.valid
    np.testing.assert_allclose(out.state.liquid,f*local.state.liquid,atol=1e-14)
    np.testing.assert_allclose(out.state.snow,f*local.state.snow,atol=1e-14)
    np.testing.assert_allclose(out.rain_throughfall,(1-f)*.001+f*local.rain_throughfall,atol=1e-14)
    assert abs(out.water_residual)<1e-12
    assert not intercept_precipitation(s,0.,0.,275.,3.,1.5,.3,1800.,INTERCEPTION,canopy_fraction=0.).valid
    opened = intercept_precipitation(s._replace(liquid=.2),0.,0.,275.,3.,0.,0.,
                                      1800.,INTERCEPTION,canopy_fraction=0.)
    assert opened.valid and opened.state.liquid == 0.
    np.testing.assert_allclose(opened.rain_throughfall, .2 / 1800.)
    def response(frac):return intercept_precipitation(s,.001,0.,298.,3.,1.5,.3,1800.,INTERCEPTION,canopy_fraction=frac).state.liquid
    eps=1e-5
    np.testing.assert_allclose(jax.grad(response)(f),(response(f+eps)-response(f-eps))/(2*eps),rtol=1e-8)


def test_partial_canopy_three_surface_mass_heat_and_full_cover_limit():
    out=jax.jit(mosaic_step)(.4)
    assert out.valid
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
    np.testing.assert_allclose(out.state.canopy.liquid,.4*out.canopy.energy.water.liquid,atol=1e-12)
    np.testing.assert_allclose(out.state.canopy.snow,.4*out.canopy.energy.water.snow,atol=1e-12)
    full=jax.jit(mosaic_step)(1.)
    old=jax.jit(advance)()
    assert full.valid and old.valid
    np.testing.assert_allclose(full.state.soil.temperature,old.state.soil.temperature,atol=1e-7)
    np.testing.assert_allclose(full.state.soil.liquid,old.state.soil.liquid,atol=1e-8)
    np.testing.assert_allclose(full.canopy.energy.temperature,old.canopy.energy.temperature,atol=1e-7)


def test_canopy_cover_gradient_through_land_heat_root():
    response=lambda f:mosaic_step(f).state.soil.temperature[0]
    f=jax.jit(response);eps=1e-4
    np.testing.assert_allclose(jax.jit(jax.grad(response))(.4),(f(.4+eps)-f(.4-eps))/(2*eps),rtol=1e-4,atol=1e-8)
