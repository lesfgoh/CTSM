"""Concurrent source increments, independent journals and atomic C/N selection."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_soil_reactions import setup
from gpu_ctsm.biogeochem.organic_transport import OrganicTransportGrid,OrganicMixingParameters
from gpu_ctsm.driver.soil_transport import soil_reaction_transport_step


def inputs():
    state,f,p=setup()
    grid=OrganicTransportGrid(jnp.array([.04,.18,.4,.8]),jnp.array([0.,.1,.3,.6,1.1]),jnp.array([.1,.2,.3]))
    return state,f._replace(depth=grid.nodes[:-1]),p,grid


def run(state,f,p,grid,diffusivity=1e-7,bedrock=3,supplemental=True):
    return soil_reaction_transport_step(state,f,p,grid,OrganicMixingParameters(diffusivity,3e-7,2.),
        5.,4.,bedrock,1800.,supplemental_nitrogen=supplemental)


@pytest.mark.parametrize('supplemental',[False,True])
def test_concurrent_sources_and_independent_column_journals(supplemental):
    state,f,p,g=inputs()
    f=f._replace(carbon_litter=jnp.full((3,3),1e-6),nitrogen_litter=jnp.full((3,3),1e-8))
    out=jax.jit(lambda s:run(s,f,p,g,supplemental=supplemental))(state)
    assert out.committed
    assert abs(out.carbon_residual)<1e-10 and abs(out.nitrogen_residual)<1e-11
    for old,source,transport in [(state.carbon,out.reactions.carbon.source_increment,out.carbon_transport),
            (state.nitrogen.organic,out.reactions.nitrogen.organic_source_increment,out.nitrogen_transport)]:
        np.testing.assert_allclose(jnp.sum((transport.concentration-old-source)*g.thickness[:,None],axis=0)
            +transport.advective_exchange+transport.diffusion_exchange,0.,atol=1e-12)
    np.testing.assert_array_equal(out.state.nitrogen.ammonium,out.reactions.state_after_reactions.nitrogen.ammonium)


def test_shallow_bedrock_folds_both_organic_elements_and_records_operator_exchange():
    state,f,p,g=inputs()
    state=state._replace(carbon=state.carbon.at[1:].set(0.),
        nitrogen=state.nitrogen._replace(organic=state.nitrogen.organic.at[1:].set(0.)))
    out=run(state,f,p,g,1e-5,1)
    assert out.committed
    np.testing.assert_array_equal(out.state.carbon[1:],0.)
    np.testing.assert_array_equal(out.state.nitrogen.organic[1:],0.)
    assert jnp.max(jnp.abs(out.carbon_transport.diffusion_exchange))>1e-6
    assert abs(out.carbon_residual)<1e-10 and abs(out.nitrogen_residual)<1e-11


@pytest.mark.parametrize('failure',['oxygen','mixing','depth','thickness'])
def test_failure_restores_every_carbon_and_nitrogen_field(failure):
    state,f,p,g=inputs();diffusivity=1e-7
    if failure=='oxygen':f=f._replace(oxygen=f.oxygen._replace(concentration=jnp.full(3,jnp.nan)))
    if failure=='mixing':diffusivity=-1e-7
    if failure=='depth':f=f._replace(depth=f.depth+.001)
    if failure=='thickness':f=f._replace(soil=f.soil._replace(thickness=f.soil.thickness*1.01))
    out=run(state,f,p,g,diffusivity)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.state,state)


def test_connected_temperature_and_mixing_gradients_and_column_vmap():
    state,f,p,g=inputs()
    def response(x):
        forcing=f._replace(soil=f.soil._replace(temperature=f.soil.temperature+x[0]))
        return run(state,forcing,p,g,1e-7*jnp.exp(x[1]))
    weights=jnp.arange(18.).reshape(3,6)
    objective=lambda x:jnp.sum(response(x).state.carbon*weights)
    point=jnp.array([0.,0.]);gradient=jax.jit(jax.grad(objective))(point)
    eps=1e-3
    expected=jnp.array([(objective(point.at[k].add(eps))-objective(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,expected,rtol=2e-6,atol=1e-8)
    assert jnp.all(jax.vmap(response)(jnp.array([[0.,0.],[.1,.2]])).committed)


def test_transport_resolves_negative_reaction_candidate_without_rejecting_valid_fluxes():
    state,f,p,g=inputs()
    carbon=state.carbon.at[:,0].set(jnp.array([100.,100.,1.]))
    state=state._replace(carbon=carbon,nitrogen=state.nitrogen._replace(organic=state.nitrogen.organic.at[:,0].set(carbon[:,0]/40.)))
    f=f._replace(soil=f.soil._replace(temperature=jnp.array([270.,285.,310.]),potential=jnp.full(3,-.1)))
    p=p._replace(lifetime_years=p.lifetime_years.at[0].set(2e-5))
    out=run(state,f,p,g,1e-3)
    assert out.reactions.flux_valid
    assert not out.reactions.reaction_valid
    assert out.committed
    assert jnp.all(out.state.carbon>=0.) and jnp.all(out.state.nitrogen.organic>=0.)
