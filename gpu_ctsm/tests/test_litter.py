import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.carbon import CohortCarbonPools
from gpu_ctsm.state.litter import FragmentingLitter,TissueLitterParameters,FragmentationParameters
from gpu_ctsm.biogeochem.litter import (adjust_fuel_partition,tissue_litter_input,fragment_litter,
    litter_total,cold_fragmenting_litter)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/litter_reference.json').read_text())


def inputs(c):
    # Source fixture is one cohort with one aggregate leaf slot.
    loss=CohortCarbonPools(jnp.array([[c['loss'][0]]]),*(jnp.array([x]) for x in c['loss'][1:]))
    p=TissueLitterParameters(jnp.array([bool(c['woody'])]),jnp.array([c['aboveground_fraction']]),
        jnp.array([c['leaf_chemistry']]),jnp.array([c['root_chemistry']]),jnp.array([c['fuel_fraction']]))
    args=(loss,jnp.array([c['density']]),jnp.array([c['diameter']]),jnp.array([c['root_fraction']]),p)
    initial=FragmentingLitter(*(jnp.array(c['initial'][name]) for name in FragmentingLitter._fields))
    rates=FragmentationParameters(jnp.array(c['wood_rate']),jnp.array(c['fine_rate']),jnp.array(c['max_rooting_index']))
    return args,initial,rates


def flat(p):return jnp.concatenate([jnp.ravel(x) for x in p])


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_living_tissue_partition_fragmentation_and_integration(c):
    args,state,rates=inputs(c)
    partition=jax.jit(adjust_fuel_partition)(args[2],args[4].fuel_fraction)
    assert jnp.all(partition.valid)
    np.testing.assert_allclose(partition.fractions[0],c['expected']['fuel_fraction'],rtol=1e-13,atol=1e-14)
    addition=jax.jit(lambda *a:tissue_litter_input(*a,
        herbivory_return=jnp.array([c['herbivory_consumed']*c['herbivory_efficiency']])))(*args)
    assert addition.valid
    out=jax.jit(fragment_litter)(state,addition,rates,jnp.array(c['temperature_scalar']),jnp.array(c['moisture_scalar']))
    assert out.valid
    for actual,name in ((addition.pools,'input'),(out.fragmented,'fragmented'),(out.state,'state')):
        np.testing.assert_allclose(flat(actual),c['expected'][name],rtol=1e-13,atol=1e-14)
    assert abs(out.residual)<1e-12 and abs(addition.residual)<1e-12


def test_new_litter_has_one_day_delay_and_inactive_layers_hold_their_pools():
    args,state,rates=inputs(REFERENCE['cases'][0])
    addition=tissue_litter_input(*args)
    zero=cold_fragmenting_litter(3)
    out=fragment_litter(zero,addition,rates,jnp.ones(3),jnp.ones(3))
    assert out.valid and litter_total(out.fragmented)==0.
    jax.tree.map(np.testing.assert_array_equal,out.state,addition.pools)
    second=fragment_litter(out.state,addition,rates._replace(max_rooting_index=jnp.array(1)),jnp.ones(3),jnp.ones(3))
    assert second.valid and litter_total(second.fragmented)>0.
    np.testing.assert_array_equal(second.fragmented.below_wood[:,1:],0.)
    np.testing.assert_array_equal(second.fragmented.root[:,1:],0.)


def test_density_units_grass_routing_batching_and_conditional_gradient():
    args,state,rates=inputs(REFERENCE['cases'][0])
    loss,density,diameter,root,p=args
    loss=jax.tree.map(lambda x:jnp.concatenate((x,x),axis=0),loss)
    p=jax.tree.map(lambda x:jnp.concatenate((x,x),axis=0),p)._replace(woody=jnp.array([True,False]))
    root=jnp.concatenate((root,root),axis=0);diameter=jnp.array([10.,1.])
    def response(density):
        inc=tissue_litter_input(loss,density,diameter,root,p)
        out=fragment_litter(state,inc,rates,jnp.ones(3),jnp.ones(3))
        return out
    density=jnp.array([.02,.03]);out=jax.jit(response)(density)
    assert out.valid
    np.testing.assert_allclose(out.input.source,jnp.sum(density)*sum(REFERENCE['cases'][0]['loss']),rtol=1e-13)
    grad=jax.jit(jax.grad(lambda d:litter_total(response(d).state)))(density)
    np.testing.assert_allclose(grad,jnp.full(2,sum(REFERENCE['cases'][0]['loss'])),rtol=1e-12)
    eps=1e-5
    numerical=(litter_total(response(density.at[0].add(eps)).state)-litter_total(response(density.at[0].add(-eps)).state))/(2*eps)
    np.testing.assert_allclose(grad[0],numerical,rtol=1e-9)
    batched=jax.vmap(response)(jnp.stack((density,density*2.)))
    assert jnp.all(batched.valid)
    np.testing.assert_allclose(batched.input.source[1],2.*batched.input.source[0],rtol=1e-13)


def test_invalid_profiles_parameters_and_excess_fragmentation_are_proposals_not_repairs():
    args,state,rates=inputs(REFERENCE['cases'][0]);loss,density,diameter,root,p=args
    assert not tissue_litter_input(loss,density,diameter,root*.5,p).valid
    assert not tissue_litter_input(loss,-density,diameter,root,p).valid
    assert not tissue_litter_input(loss,density,diameter,root,p._replace(leaf_chemistry=p.leaf_chemistry*.5)).valid
    assert not adjust_fuel_partition(1.,jnp.array([0.,0.,0.,1.])).valid
    addition=tissue_litter_input(*args)
    excessive=fragment_litter(state,addition,rates._replace(wood_rate=jnp.full(4,1000.)),jnp.ones(3),jnp.ones(3))
    assert not excessive.valid and jnp.any(excessive.state.above_wood<0.)
    assert not fragment_litter(state,addition,rates,jnp.full(3,jnp.nan),jnp.ones(3)).valid
    assert not fragment_litter(state,addition,rates._replace(max_rooting_index=jnp.array(4)),jnp.ones(3),jnp.ones(3)).valid


def test_inactive_nan_cohort_padding_cannot_contaminate_patch_litter():
    args,_,_=inputs(REFERENCE['cases'][0]);loss,density,diameter,root,p=args
    pad=lambda x:jnp.concatenate((x,jnp.full_like(x,jnp.nan)),axis=0)
    padded=jax.tree.map(pad,loss);traits=jax.tree.map(pad,p._replace(woody=p.woody.astype(float)))
    out=tissue_litter_input(padded,pad(density),pad(diameter),pad(root),traits,
        herbivory_return=jnp.array([0.,jnp.nan]),active=jnp.array([True,False]))
    expected=tissue_litter_input(*args)
    assert out.valid
    jax.tree.map(np.testing.assert_array_equal,out.pools,expected.pools)
