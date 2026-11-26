"""Native aerenchyma/ebullition cases, patch limits and conditional AD."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_exchange import (AerenchymaForcing,AerenchymaParameters,aerenchyma_potential,
    aerenchyma_column,methane_ebullition,fates_tiller_porosity)
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_exchange_reference.json').read_text())


def aere_inputs(c):
    f=AerenchymaForcing(*(None if c[k] is None else jnp.array(c[k]) for k in AerenchymaForcing._fields))
    p=AerenchymaParameters(*(jnp.array(c[k]) for k in AerenchymaParameters._fields))
    flags={k:c[k] for k in ['vegetated','saturated','transpiration_loss','prognostic_oxidation']}
    return f,p,flags


def ebul(c,scale=1.,temperature_shift=0.):
    return methane_ebullition(jnp.array(c['methane'])*scale,jnp.array(c['temperature'])+temperature_shift,jnp.array(c['porosity']),
        jnp.array(c['nodes']),jnp.array(c['interfaces']),c['water_table_layer'],c['atmospheric_pressure'],c['surface_water'],
        c['surface_fraction'],c['maximum_saturation'],c['timestep'],saturated=c['saturated'])


@pytest.mark.parametrize('case',REFERENCE['aerenchyma'],ids=lambda c:c['name'])
def test_native_complete_site_aerenchyma(case):
    f,p,flags=aere_inputs(case)
    out=jax.jit(lambda f:aerenchyma_potential(f,p,case['jwt'],**flags))(f)
    assert out.valid
    for field in ['transpiration','diffusion','oxygen_import','final_tiller_porosity']:
        np.testing.assert_allclose(jnp.atleast_1d(getattr(out,field)),case['expected'][field],rtol=2e-13,atol=1e-23)


@pytest.mark.parametrize('case',REFERENCE['ebullition'],ids=lambda c:c['name'])
def test_native_ebullition_body(case):
    out=jax.jit(lambda:ebul(case))()
    assert out.valid
    np.testing.assert_allclose(out.rate,case['expected']['rate'],rtol=2e-13,atol=1e-22)
    active=(jnp.arange(3)+1>case['water_table_layer'])&(jnp.array(case['temperature'])>273.15)
    for field in ['pressure','saturation_ratio']:
        np.testing.assert_allclose(jnp.where(active,getattr(out,field),0.),case['expected'][field],rtol=2e-13,atol=1e-22)


def test_sequential_porosity_differs_from_a_single_per_layer_scaling():
    f,p,flags=aere_inputs(REFERENCE['aerenchyma'][0])
    out=aerenchyma_potential(f,p,0,**flags)
    np.testing.assert_allclose(out.porosity_history,[.06,.012,.0024],rtol=1e-14)
    f=f._replace(temperature=f.temperature.at[1].set(273.15))
    mixed=aerenchyma_potential(f,p,0,**flags)
    np.testing.assert_allclose(mixed.porosity_history,[.06,.06,.012],rtol=1e-14)
    np.testing.assert_allclose(fates_tiller_porosity(jnp.array([0.,.5,1.]),.1),[.03,.165,.3],rtol=1e-14)


def test_ebullition_demand_not_silently_capped_before_transport():
    c=next(c for c in REFERENCE['ebullition'] if c['name']=='strong_supersaturation');out=ebul(c)
    assert jnp.all(out.rate>jnp.array(c['methane'])/c['timestep'])
    ordinary=ebul(REFERENCE['ebullition'][0]);ponded=ebul(REFERENCE['ebullition'][1])
    assert jnp.all(ponded.pressure>ordinary.pressure)
    assert jnp.all(ponded.rate<=ordinary.rate)


def test_patch_access_is_capped_before_weighting_and_transpiration_is_a_subset():
    f,p,flags=aere_inputs(REFERENCE['aerenchyma'][0]);dt=1800.;weights=jnp.array([.2,.8])
    def patch(mult):return aerenchyma_potential(f._replace(transpiration=f.transpiration*mult),p,0,**flags)
    potential=jax.vmap(patch)(jnp.array([1.,1e6]));production=jnp.full(3,1e-7)
    out=aerenchyma_column(f.methane,production,potential,weights,dt)
    assert out.valid
    expected=jnp.minimum(potential.diffusion+potential.transpiration,f.methane/dt+production)
    np.testing.assert_allclose(out.methane,jnp.sum(expected*weights[:,None],axis=0),rtol=1e-14)
    assert jnp.all(out.transpiration<=out.methane)
    assert jnp.all(out.methane<=(f.methane/dt+production)*(1.+1e-14))
    wrong=jnp.minimum(jnp.sum((potential.diffusion+potential.transpiration)*weights[:,None],axis=0),f.methane/dt+production)
    assert jnp.any(jnp.abs(out.methane-wrong)>1e-7)
    assert not aerenchyma_column(f.methane,production,potential,weights*.5,dt).valid


def test_exchange_gradients_and_batched_columns():
    f,p,flags=aere_inputs(REFERENCE['aerenchyma'][0])
    def objective(x):
        out=aerenchyma_potential(f._replace(temperature=f.temperature+x[0],methane=f.methane*x[1]),p,0,**flags)
        return jnp.sum(out.transpiration+out.diffusion+out.oxygen_import)
    point=jnp.array([0.,1.]);gradient=jax.jit(jax.grad(objective))(point);eps=1e-4
    fd=jnp.array([(objective(point.at[k].add(eps))-objective(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-7,atol=1e-13)
    c=REFERENCE['ebullition'][0];response=lambda x:jnp.sum(ebul(c,x[0],x[1]).rate)
    point=jnp.array([1.,0.]);gradient=jax.jit(jax.grad(response))(point)
    fd=jnp.array([(response(point.at[k].add(eps))-response(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-7,atol=1e-13)
    batch=jax.vmap(lambda scale:ebul(c,scale))(jnp.array([1.,2.]))
    direct=methane_ebullition(jnp.array(c['methane'])[None,:]*jnp.array([1.,2.])[:,None],jnp.array(c['temperature']),
        jnp.array(c['porosity']),jnp.array(c['nodes']),jnp.array(c['interfaces']),0,c['atmospheric_pressure'],
        c['surface_water'],c['surface_fraction'],c['maximum_saturation'],c['timestep'])
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-14),direct,batch)


@pytest.mark.parametrize('field,value',[('porosity',[0.,.5,.5]),('methane',[-1.,1.,1.]),('path_resistance',0.)])
def test_invalid_aerenchyma_inputs(field,value):
    f,p,flags=aere_inputs(REFERENCE['aerenchyma'][0])
    if field in AerenchymaForcing._fields:f=f._replace(**{field:jnp.array(value)})
    else:p=p._replace(**{field:jnp.array(value)})
    assert not aerenchyma_potential(f,p,0,**flags).valid


@pytest.mark.parametrize('overrides',[dict(water_table_layer=4),dict(surface_fraction=-.1),dict(atmospheric_pressure=0.),
    dict(interfaces=[0.,.1,.09,.6]),dict(timestep=0.)])
def test_invalid_ebullition_inputs(overrides):
    assert not ebul(dict(REFERENCE['ebullition'][0],**overrides)).valid


@pytest.mark.parametrize('case',REFERENCE['column'],ids=lambda c:c['name'])
def test_compiled_native_patch_caps_and_serial_column_accumulation(case):
    from gpu_ctsm.biogeochem.methane_exchange import AerenchymaPotential
    potential=AerenchymaPotential(jnp.array(case['transpiration']),jnp.array(case['diffusion']),jnp.array(case['oxygen_import']),
        jnp.zeros((2,3)),jnp.zeros(2),jnp.ones(2,dtype=bool))
    out=jax.jit(aerenchyma_column)(jnp.array(case['methane']),jnp.array(case['production']),potential,
        jnp.array(case['patch_weights']),case['timestep'])
    assert out.valid
    for key in ['methane','transpiration','oxygen_import']:
        np.testing.assert_allclose(getattr(out,key),case['expected'][key],rtol=2e-14,atol=1e-23)
