import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.decomposition_scalars import (
    DecompositionScalarParameters,decomposition_soil_potential,vertical_decomposition_scalars)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/decomposition_scalars_reference.json').read_text())


def parameters(c):
    return DecompositionScalarParameters(*(jnp.array(c[name]) for name in DecompositionScalarParameters._fields))


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_soil_potential_and_vertical_decomposition_scalars(c):
    potential=jax.jit(decomposition_soil_potential)(*(jnp.array(c[key]) for key in
        ('liquid','thickness','porosity','saturated_suction','exponent')))
    assert potential.valid
    np.testing.assert_allclose(potential.value,c['expected']['soil_potential'],rtol=1e-13,atol=1e-14)
    out=jax.jit(lambda t,psi,z,p:vertical_decomposition_scalars(t,psi,z,p,
        temperature_mode='century' if c['century'] else 'q10',normalize_q10=c['normalize'],
        use_methane=c['methane'],anoxia=c['anoxia'],oxygen_stress=jnp.array(c['oxygen_stress'])))(
            jnp.array(c['temperature']),jnp.array(c['potential']),jnp.array(c['depth']),parameters(c))
    assert out.valid
    np.testing.assert_allclose(jnp.concatenate(out[:4]),c['expected']['scalars'],rtol=1e-13,atol=1e-14)


def test_soil_water_to_decomposition_response_gradient_and_batching():
    c=REFERENCE['cases'][0];p=parameters(c)
    t=jnp.array([285.,290.,300.]);dz=jnp.array(c['thickness']);z=jnp.array(c['depth'])
    def response(water):
        potential=decomposition_soil_potential(water,dz,jnp.full(3,.45),jnp.full(3,100.),jnp.full(3,4.))
        out=vertical_decomposition_scalars(t,potential.value,z,p)
        return jnp.sum(out.temperature*out.moisture*out.depth),out.valid&potential.valid
    water=jnp.array([5.,15.,30.]);value,valid=jax.jit(response)(water)
    assert valid
    derivative=jax.jit(jax.grad(lambda w:response(w)[0]))(water)
    eps=1e-4
    for i in range(3):
        numerical=(response(water.at[i].add(eps))[0]-response(water.at[i].add(-eps))[0])/(2*eps)
        np.testing.assert_allclose(derivative[i],numerical,rtol=1e-7,atol=1e-10)
    assert jnp.all(derivative>0.)
    values,valid=jax.vmap(response)(jnp.stack((water,water*1.1)))
    assert jnp.all(valid) and values[1]>values[0]


def test_reference_normalization_and_soil_potential_bounds_are_explicit():
    c=REFERENCE['cases'][0];p=parameters(c)
    t=jnp.array([288.15]);psi=jnp.array([-.01]);z=jnp.array([0.])
    normalized=vertical_decomposition_scalars(t,psi,z,p)
    century=vertical_decomposition_scalars(t,psi,z,p,temperature_mode='century',normalize_q10=False)
    np.testing.assert_allclose(normalized.temperature,century.temperature,rtol=1e-13)
    wet=decomposition_soil_potential(jnp.array([45.,90.,0.]),jnp.full(3,.1),jnp.full(3,.45),jnp.full(3,100.),jnp.full(3,4.))
    np.testing.assert_allclose(wet.value,[-.00098,-.00098/16.,-15.],rtol=1e-13)


def test_invalid_configuration_and_state_do_not_become_valid_scalars():
    c=REFERENCE['cases'][0];p=parameters(c)
    args=(jnp.array(c['temperature']),jnp.array(c['potential']),jnp.array(c['depth']))
    for bad in (p._replace(q10=jnp.array(-1.)),p._replace(minimum_potential=p.maximum_potential),
            p._replace(depth_efolding=jnp.array(0.))):
        assert not vertical_decomposition_scalars(*args,bad).valid
    assert not vertical_decomposition_scalars(args[0],jnp.ones(3),args[2],p).valid
    with pytest.raises(ValueError,match='cannot both'):
        vertical_decomposition_scalars(*args,p,temperature_mode='century')
    with pytest.raises(ValueError,match='requires methane'):
        vertical_decomposition_scalars(*args,p,anoxia=True)
