"""Compiled selected-source cascade, independent C journals and AD."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.decomposition_scalars import DecompositionScalars
from gpu_ctsm.biogeochem.decomposition import (century_cascade,century_rate_constants,
    carbon_cascade_proposal,fates_litter_pool_flux,DONOR)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/decomposition_reference.json').read_text())


def setup(c):
    scalars=DecompositionScalars(*(jnp.array(c[key]) for key in ('temperature','moisture','oxygen','depth')),jnp.array(True))
    cascade=century_cascade(jnp.array(c['sand']),jnp.array(c['respiration_fractions']))
    rates=century_rate_constants(jnp.array(c['lifetime_years']),scalars,
        days_per_year=c['days_per_year'],spinup_multiplier=jnp.array(c['spinup_multiplier']))
    return scalars,cascade,rates


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_texture_rates_potential_actual_and_carbon_source_vector(c):
    scalars,cascade,rates=setup(c)
    out=jax.jit(carbon_cascade_proposal)(jnp.array(c['carbon']),jnp.array(c['input_flux']),rates,cascade,
        jnp.array(c['mineral_nitrogen']),jnp.array(c['immobilization_fraction']),c['timestep'])
    assert cascade.valid and rates.valid and out.valid
    actual=dict(path=cascade.path,respiration_fraction=cascade.respiration,rates=rates.value,
        **{name:getattr(out,name) for name in out._fields if name not in ('residual','valid','flux_valid')})
    for name,values in actual.items():
        np.testing.assert_allclose(values.ravel(),c['expected'][name],rtol=1e-12,atol=1e-13,err_msg=name)
    assert jnp.all(jnp.abs(out.residual)<1e-12)
    dz=jnp.array([.05,.15,.3]);dt=c['timestep']
    journal=jnp.sum((out.carbon_after_reactions-jnp.array(c['carbon'])-jnp.array(c['input_flux'])*dt)*dz[:,None])
    journal+=jnp.sum(out.respiration*dt*dz[:,None])
    assert abs(journal)<1e-12


def test_incoming_fates_litter_waits_until_next_step_and_limitation_is_selective():
    c=REFERENCE['cases'][0];_,cascade,rates=setup(c)
    chemical=jnp.arange(9,dtype=float).reshape(3,3)*1e-5
    incoming=fates_litter_pool_flux(chemical)
    np.testing.assert_array_equal(incoming[:,:3],chemical.T)
    np.testing.assert_array_equal(incoming[:,3:],0.)
    empty=carbon_cascade_proposal(jnp.zeros((3,6)),incoming,rates,cascade,jnp.zeros((3,8)),jnp.zeros(3),1800.)
    assert empty.valid
    np.testing.assert_array_equal(empty.actual_loss,0.)
    np.testing.assert_allclose(empty.carbon_after_reactions,incoming*1800.,rtol=1e-13)
    stock=jnp.array(c['carbon']);demand=jnp.array(c['mineral_nitrogen'])
    limited=carbon_cascade_proposal(stock,incoming,rates,cascade,demand,jnp.zeros(3),1800.)
    assert limited.valid
    np.testing.assert_array_equal(jnp.where(demand>0.,limited.actual_loss,0.),0.)
    np.testing.assert_array_equal(jnp.where(demand<=0.,limited.actual_loss,0.),
        jnp.where(demand<=0.,limited.potential_loss,0.))


def test_cascade_moisture_to_persistent_carbon_gradient_batch_and_reference_paths():
    c=REFERENCE['cases'][0];scalars,cascade,_=setup(c)
    stock=jnp.array(c['carbon']);incoming=jnp.array(c['input_flux'])
    def response(w):
        rates=century_rate_constants(jnp.array(c['lifetime_years']),scalars._replace(moisture=w),days_per_year=365.)
        return carbon_cascade_proposal(stock,incoming,rates,cascade,jnp.array(c['mineral_nitrogen']),
            jnp.array(c['immobilization_fraction']),1800.)
    w=scalars.moisture;out=jax.jit(response)(w)
    assert out.valid
    f=lambda w:jnp.sum(response(w).carbon_after_reactions)
    gradient=jax.jit(jax.grad(f))(w);eps=1e-4
    for i in range(3):
        np.testing.assert_allclose(gradient[i],(f(w.at[i].add(eps))-f(w.at[i].add(-eps)))/(2*eps),rtol=1e-7,atol=1e-9)
    assert jnp.all(gradient<0.)
    batches=jax.vmap(response)(jnp.stack((w,w*.8)))
    assert jnp.all(batches.valid)
    # Path fractions leaving each of the six donors sum to one.
    for donor in range(6):
        np.testing.assert_allclose(jnp.sum(jnp.where(DONOR==donor,cascade.path,0.),axis=-1),1.,rtol=1e-14)


def test_invalid_parameters_overdraw_and_incoherent_n_demand_are_rejected():
    c=REFERENCE['cases'][0];scalars,cascade,rates=setup(c)
    assert not century_cascade(jnp.array([-1.,50.,100.]),jnp.array(c['respiration_fractions'])).valid
    tau=jnp.array(c['lifetime_years'])
    assert not century_rate_constants(tau.at[2].set(.2),scalars,days_per_year=365.).valid
    assert not century_rate_constants(tau.at[0].set(0.),scalars,days_per_year=365.).valid
    assert not century_rate_constants(tau,scalars,days_per_year=365.,
        spinup_multiplier=jnp.array([1.,1.,2.,1.,1.,1.])).valid
    assert not century_rate_constants(tau,scalars._replace(temperature=-scalars.temperature,
        moisture=-scalars.moisture),days_per_year=365.).valid
    stock=jnp.array(c['carbon']);incoming=jnp.array(c['input_flux']);demand=jnp.array(c['mineral_nitrogen'])
    excess=carbon_cascade_proposal(stock,incoming,rates,cascade,demand,jnp.ones(3),1e12)
    assert not excess.valid and jnp.any(excess.carbon_after_reactions<0.)
    needs_transport=carbon_cascade_proposal(stock,jnp.zeros_like(stock),rates,cascade,demand,jnp.ones(3),1e8)
    assert not needs_transport.valid and needs_transport.flux_valid
    assert not carbon_cascade_proposal(stock,incoming,rates,cascade,demand,jnp.full(3,2.),1800.).valid
    assert not carbon_cascade_proposal(jnp.zeros_like(stock),incoming,rates,cascade,demand,jnp.ones(3),1800.).valid
    assert not carbon_cascade_proposal(stock,incoming,rates._replace(value=rates.value.at[0,0].set(jnp.nan)),
        cascade,jnp.zeros_like(demand),jnp.ones(3),1800.).valid
    assert not carbon_cascade_proposal(stock,incoming,rates,cascade._replace(path=cascade.path*.5),
        demand,jnp.ones(3),1800.).valid
    with pytest.raises(ValueError,match='six-pool'):
        carbon_cascade_proposal(stock[:,:5],incoming[:,:5],rates,cascade,demand,jnp.ones(3),1800.)


def test_physical_water_potential_scalar_rate_and_carbon_chain_gradient():
    from gpu_ctsm.biogeochem.decomposition_scalars import (
        decomposition_soil_potential,vertical_decomposition_scalars,DecompositionScalarParameters)
    c=REFERENCE['cases'][0];_,cascade,_=setup(c)
    parameters=DecompositionScalarParameters(2.,4.,-15.,-.01,.5,.1)
    def response(water):
        psi=decomposition_soil_potential(water,jnp.array([.05,.15,.3]),jnp.full(3,.45),
            jnp.full(3,100.),jnp.full(3,4.))
        scalars=vertical_decomposition_scalars(jnp.array([285.,290.,300.]),psi.value,
            jnp.array([.025,.125,.35]),parameters)
        rates=century_rate_constants(jnp.array(c['lifetime_years']),scalars,days_per_year=365.)
        out=carbon_cascade_proposal(jnp.array(c['carbon']),jnp.array(c['input_flux']),rates,cascade,
            jnp.array(c['mineral_nitrogen']),jnp.array(c['immobilization_fraction']),1800.)
        return jnp.sum(out.carbon_after_reactions),psi.valid&out.valid
    water=jnp.array([5.,15.,30.]);_,valid=jax.jit(response)(water)
    assert valid
    f=lambda w:response(w)[0]
    derivative=jax.jit(jax.grad(f))(water);eps=1e-4
    for i in range(3):
        numerical=(f(water.at[i].add(eps))-f(water.at[i].add(-eps)))/(2*eps)
        np.testing.assert_allclose(derivative[i],numerical,rtol=2e-6,atol=1e-9)
    assert jnp.all(derivative<0.)
