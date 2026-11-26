import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.organic_transport import (OrganicTransportGrid,OrganicMixingParameters,
    OrganicTransportCoefficients,prepare_organic_transport,transport_acceleration,organic_transport,SOURCE_EPSILON)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/organic_transport_reference.json').read_text())


def inputs(c):
    grid=OrganicTransportGrid(*(jnp.array(c[key]) for key in ('nodes','interfaces','thickness')))
    params=OrganicMixingParameters(*(jnp.array(c[key]) for key in
        ('diffusivity','cryoturbation_diffusivity','maximum_active_layer_depth','maximum_cryoturbation_depth','advection')))
    bedrock=jnp.array(c['bedrock'],jnp.int32)
    coefficients=prepare_organic_transport(grid,c['active_layer'],c['last_year_active_layer'],bedrock,params)
    acceleration=transport_acceleration(jnp.array(c['pool_factors']),c['latitude'],accelerated=c['accelerated'])
    return grid,params,bedrock,coefficients,acceleration


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_profiles_patankar_bands_native_solve_and_bedrock_fold(c):
    grid,_,bedrock,coefficients,acceleration=inputs(c)
    assert SOURCE_EPSILON==REFERENCE['epsilon']
    assert coefficients.valid and acceleration.valid
    np.testing.assert_allclose(coefficients.advection,c['expected']['raw_advection'],rtol=1e-13,atol=1e-30)
    np.testing.assert_allclose(coefficients.diffusivity,c['expected']['raw_diffusivity'],rtol=1e-13,atol=1e-30)
    out=jax.jit(lambda old,source:organic_transport(old,source,grid,coefficients,bedrock,
        c['timestep'],spinup_multiplier=acceleration.value))(jnp.array(c['concentration']),jnp.array(c['source']))
    assert out.valid
    for pool,expected in enumerate(c['expected']['pools']):
        for name,reference in expected.items():
            values=getattr(out,name)
            actual=values[:,pool] if name in ('concentration','transport_tendency') else values[pool]
            np.testing.assert_allclose(actual,reference,rtol=2e-11,atol=1e-13,err_msg=name)
    np.testing.assert_allclose(out.residual,0.,atol=1e-10)
    if c['bedrock']<c['n']:np.testing.assert_array_equal(out.concentration[c['bedrock']:],0.)


def test_source_operator_exchange_is_explicit_not_suppressed_or_renamed_respiration():
    c=next(c for c in REFERENCE['cases'] if c['name']=='shallow_bedrock_empty_below')
    grid,_,bedrock,coefficients,_=inputs(c)
    old=jnp.array(c['concentration']);source=jnp.array(c['source'])
    out=organic_transport(old,source,grid,coefficients,bedrock,c['timestep'])
    assert out.valid and jnp.max(jnp.abs(out.diffusion_exchange))>1e-8
    naive=jnp.sum((out.concentration-old-source)*grid.thickness[:,None],axis=0)
    assert jnp.max(jnp.abs(naive))>1e-8
    np.testing.assert_allclose(naive+out.advective_exchange+out.diffusion_exchange,0.,atol=1e-11)
    assert jnp.all(out.folded_mass>0.)


def test_concurrent_diffusion_can_accept_valid_sources_with_negative_reaction_candidate():
    c=next(c for c in REFERENCE['cases'] if c['name']=='negative_reaction_candidate')
    grid,_,bedrock,coefficients,_=inputs(c)
    old=jnp.array(c['concentration']);source=jnp.array(c['source'])
    assert jnp.any(old+source<0.)
    out=jax.jit(lambda src:organic_transport(old,src,grid,coefficients,bedrock,c['timestep']))(source)
    assert out.valid and jnp.all(out.concentration>=0.)


def test_transport_gradients_wrt_mixing_and_sources_and_column_batching():
    c=REFERENCE['cases'][0];grid,params,bedrock,_,_=inputs(c)
    old=jnp.array(c['concentration']);source=jnp.array(c['source'])
    def response(scale):
        coefficients=prepare_organic_transport(grid,c['active_layer'],c['last_year_active_layer'],bedrock,
            params._replace(diffusivity=params.diffusivity*scale))
        return organic_transport(old,source,grid,coefficients,bedrock,c['timestep'])
    f=lambda scale:response(scale).concentration[0,0]
    derivative=jax.jit(jax.grad(f))(1.);eps=1e-4
    np.testing.assert_allclose(derivative,(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-7,atol=1e-9)
    assert derivative>0.
    batch=jax.vmap(response)(jnp.array([.5,1.]))
    assert jnp.all(batch.valid)
    coefficients=prepare_organic_transport(grid,c['active_layer'],c['last_year_active_layer'],bedrock,params)
    total=lambda src:jnp.sum(organic_transport(old,src,grid,coefficients,bedrock,c['timestep']).concentration*grid.thickness[:,None])
    gradient=jax.jit(jax.grad(total))(source)
    np.testing.assert_allclose(gradient,jnp.broadcast_to(grid.thickness[:,None],source.shape),rtol=1e-12,atol=1e-13)


def test_invalid_geometry_coefficients_and_bedrock_do_not_become_valid_transport():
    c=REFERENCE['cases'][0];grid,params,bedrock,coefficients,_=inputs(c)
    old=jnp.array(c['concentration']);source=jnp.array(c['source'])
    assert not organic_transport(old,source,grid,coefficients,jnp.array(0),1800.).valid
    assert not organic_transport(old,source,grid,coefficients._replace(diffusivity=-coefficients.diffusivity),bedrock,1800.).valid
    assert not prepare_organic_transport(grid,jnp.nan,0.,bedrock,params).valid
    assert not transport_acceleration(jnp.ones(2),100.,accelerated=True).valid
    with pytest.raises(ValueError,match='ghost geometry'):
        organic_transport(old,source,grid._replace(nodes=grid.nodes[:-1]),coefficients,bedrock,1800.)
    with pytest.raises(ValueError,match='integer'):
        organic_transport(old,source,grid,coefficients,1.,1800.)
