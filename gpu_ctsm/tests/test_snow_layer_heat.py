"""Distributed solar heat enters enthalpy once and scales by covered area once."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.biogeophys.snow_layers import layered_snow_step
from gpu_ctsm.biogeophys.snow_area import covered_snow_step
from gpu_ctsm.radiation.snow_absorption import snow_layer_shortwave

STATE=SnowLayers(jnp.array([15.,15.,0.]),
    enthalpy(jnp.array([260.,260.,273.15]),jnp.zeros(3),jnp.array([15.,15.,0.])),
    jnp.array([.05,.05,0.]))


def test_distributed_heat_changes_profile_preserves_total_energy():
    def solve(layers):
        return layered_snow_step(STATE,0.,0.,260.,260.,50.,60.,layer_heat=layers)
    distributed=jax.jit(solve)(jnp.array([10.,40.,0.]))
    top=jax.jit(solve)(jnp.zeros(3))
    assert distributed.valid&top.valid
    assert distributed.layer_temperature[1]>top.layer_temperature[1]
    assert distributed.layer_temperature[0]<top.layer_temperature[0]
    np.testing.assert_allclose(jnp.sum(distributed.state.enthalpy-STATE.enthalpy),
        60.*(50.-distributed.ground_heat),atol=2e-8)
    assert abs(distributed.energy_residual)<1e-7
    derivative=jax.jacfwd(lambda fraction:solve(jnp.array([50.*fraction,50.*(1.-fraction),0.])).state.enthalpy)(.2)
    fd=(solve(jnp.array([10.005,39.995,0.])).state.enthalpy-
        solve(jnp.array([9.995,40.005,0.])).state.enthalpy)/.0002
    np.testing.assert_allclose(derivative,fd,rtol=2e-6,atol=1e-5)
    assert not solve(jnp.array([0.,40.,10.])).valid  # no energy into inactive padding


def test_covered_area_scales_heat_profile_once():
    fraction=.25
    column=jax.tree.map(lambda x:x*fraction,STATE)
    layerheat=jnp.array([10.,40.,0.])
    local=layered_snow_step(STATE,0.,0.,260.,260.,50.,60.,layer_heat=layerheat)
    covered=covered_snow_step(column,fraction,0.,0.,260.,260.,50.*fraction,60.,layer_heat=fraction*layerheat)
    assert local.valid&covered.valid
    np.testing.assert_allclose(covered.state.enthalpy,fraction*local.state.enthalpy,rtol=1e-14,atol=1e-9)
    np.testing.assert_allclose(covered.ground_heat,fraction*local.ground_heat,rtol=1e-13)


def test_cached_optical_absorption_to_snow_heat_gradient_and_budget():
    factors=jnp.zeros((4,2,2)).at[0].set(.3).at[1].set(.4).at[3].set(.3)
    mask=jnp.array([True,True,False])
    def advance(scale):
        profile=snow_layer_shortwave(factors,mask,mask,jnp.array([100.,50.])*scale,
            jnp.array([20.,30.])*scale,200.*scale,200.*scale,.1)
        # Soil transmission is a separate source; it is excluded from net
        # snow heat. The entire remaining snow absorption enters exactly once.
        flux=profile.current_absorbed
        result=layered_snow_step(STATE,0.,0.,260.,260.,jnp.sum(flux[:-1]),60.,layer_heat=flux[:-1])
        return profile,result
    profile,result=jax.jit(advance)(1.)
    assert profile.valid&result.valid
    np.testing.assert_allclose(jnp.sum(result.state.enthalpy-STATE.enthalpy)/60.+result.ground_heat+
                               profile.current_absorbed[-1],200.,atol=1e-8)
    analytic=jax.grad(lambda scale:jnp.sum(advance(scale)[1].state.enthalpy))(1.)
    fd=(jnp.sum(advance(1.0001)[1].state.enthalpy)-jnp.sum(advance(.9999)[1].state.enthalpy))/.0002
    np.testing.assert_allclose(analytic,fd,rtol=1e-7)
