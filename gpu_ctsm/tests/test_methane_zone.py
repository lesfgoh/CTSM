"""Connected gas concentration transaction with whole-zone journals/rollback."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_methane_diffusion import inputs as soil_inputs,REFERENCE as PHASE
from test_methane_production import inputs as production_inputs,REFERENCE as PROD
from test_methane_exchange import aere_inputs,REFERENCE as EXCHANGE
from gpu_ctsm.biogeochem.methane_surface import SurfaceGasState
from gpu_ctsm.biogeochem.methane_oxidation import MethaneOxidationParameters
from gpu_ctsm.driver.methane_zone import (MethaneZoneState,MethanePatchBoundary,MethaneZoneForcing,MethaneZoneParameters,methane_zone_step)


def setup():
    soil,d,snow=soil_inputs(PHASE['cases'][0]);mf,mp,_=production_inputs(PROD['cases'][0]);af,ap,_=aere_inputs(EXCHANGE['aerenchyma'][0])
    patches=MethanePatchBoundary(jnp.stack([af.effective_roots]*2),jnp.stack([af.root_fraction]*2),jnp.array([.001,.002]),
        jnp.array([600.,400.]),jnp.array([.01,.02]),jnp.array([.3,.03]),jnp.array([True,True]),jnp.array([.3,.7]),
        jnp.array([1e-5,2e-5]),jnp.array([2e-5,1e-5]))
    forcing=MethaneZoneForcing(soil,snow,af.nodes,jnp.array([0.,.1,.3,.6]),jnp.array([-10000.,-1000.,0.]),mf,patches,
        jnp.array([8e-5,8.6]),.01,20.,.2,.05,101325.)
    params=MethaneZoneParameters(mp,MethaneOxidationParameters(1.25e-5,.01,2.,-200000.,.02,.001,1.25e-6),ap,d,.9,86400.)
    state=MethaneZoneState(jnp.full(3,10.),jnp.array([.4,.5,.6]),SurfaceGasState(jnp.array(.01),jnp.array(.1),jnp.array(.05)),jnp.ones(3))
    return state,forcing,params


@pytest.mark.parametrize('saturated',[False,True])
def test_atomic_zone_concentrations_and_independent_gas_journals(saturated):
    state,f,p=setup();jwt=0 if saturated else 1
    out=jax.jit(lambda s:methane_zone_step(s,f,p,jwt,1800.,saturated=saturated))(state)
    assert out.committed
    assert abs(out.methane_residual)<1e-10 and abs(out.oxygen_residual)<1e-10
    assert jnp.all(out.state.methane>=0.) and jnp.all(out.state.oxygen>=0.)
    assert jnp.any(out.state.methane!=state.methane)
    if saturated:np.testing.assert_array_equal(out.state.layer_redox,state.layer_redox)
    else:assert out.state.layer_redox[0]<state.layer_redox[0]
    np.testing.assert_allclose(out.ground_conductance,f.ground_conductance,rtol=1e-14)


@pytest.mark.parametrize('failure',['stock','surface_source','geometry'])
def test_any_stage_failure_restores_gases_virtual_geometry_and_redox_together(failure):
    state,f,p=setup()
    if failure=='stock':state=state._replace(oxygen=state.oxygen.at[0].set(jnp.nan))
    if failure=='surface_source':
        state=state._replace(methane=jnp.zeros(3))
        p=p._replace(oxidation=p.oxidation._replace(maximum_unsaturated=.1))
    if failure=='geometry':f=f._replace(production=f.production._replace(thickness=f.production.thickness*1.01))
    out=methane_zone_step(state,f,p,1,1800.)
    assert not out.committed
    if failure=='surface_source':assert not out.surface.valid
    jax.tree.map(np.testing.assert_array_equal,out.state,state)


def test_repeated_zone_steps_and_end_to_end_temperature_gradient():
    state,f,p=setup()
    def response(delta):
        forcing=f._replace(soil=f.soil._replace(temperature=f.soil.temperature+delta),
            production=f.production._replace(temperature=f.production.temperature+delta))
        def step(s,_):
            out=methane_zone_step(s,forcing,p,1,1800.)
            return out.state,out.committed
        return jax.lax.scan(step,state,None,length=3)
    _,flags=jax.jit(response)(0.)
    assert jnp.all(flags)
    objective=lambda delta:jnp.sum(response(delta)[0].methane*jnp.array([1.,2.,3.]))
    derivative=jax.jit(jax.grad(objective))(0.);eps=1e-3
    np.testing.assert_allclose(derivative,(objective(eps)-objective(-eps))/(2*eps),rtol=2e-6,atol=1e-7)
    assert jnp.isfinite(derivative)
