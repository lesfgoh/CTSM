"""Compiled ch4_prod references and connected soil-to-gas demand gradients."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_production import MethaneProductionParameters,MethaneProductionForcing,methane_production
from test_soil_reactions import setup
from gpu_ctsm.driver.soil_reactions import soil_reaction_sources
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_production_reference.json').read_text())


def inputs(c):
    f=MethaneProductionForcing(*(None if c[field] is None else jnp.array(c[field]) for field in MethaneProductionForcing._fields))
    p=MethaneProductionParameters(*(jnp.array(c[field]) for field in MethaneProductionParameters._fields))
    flags={key:c[key] for key in ['saturated','anoxia','use_nitrification','use_ph','remove_cn_limitation','anoxic_microsites']}
    return f,p,flags


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_complete_source_layer_body(case):
    f,p,flags=inputs(case)
    out=jax.jit(lambda f:methane_production(f,p,case['jwt'],**flags))(f)
    assert out.valid
    for field in ['methane','oxygen_demand','seasonal_factor']:
        np.testing.assert_allclose(jnp.atleast_1d(getattr(out,field)),case['expected'][field],rtol=2e-13,atol=1e-22)


def test_source_deep_layer_fallback_and_explicit_root_and_nitrification_units():
    f,p,flags=inputs(REFERENCE['cases'][0])
    out=methane_production(f,p,0,**flags)
    base=f.respiration/12.011*p.respiration_scale
    scalar=jnp.array([.8,.4,.8])
    expected=base/scalar+f.root_respiration/12.011/f.thickness+f.potential_nitrification*2./14.
    np.testing.assert_allclose(out.oxygen_demand,expected,rtol=1e-14)
    without=methane_production(f,p,0,**dict(flags,use_nitrification=False))
    np.testing.assert_allclose(out.oxygen_demand-without.oxygen_demand,f.potential_nitrification*2./14.,rtol=1e-11)
    # Vertical-soil production has no independent freezing cutoff.
    cold=methane_production(f._replace(temperature=jnp.full(3,270.)),p,0,**flags)
    assert jnp.all(cold.methane>0.) and jnp.all(cold.oxygen_demand>0.)


def test_conditional_gradients_zero_respiration_and_independent_columns():
    f,p,flags=inputs(REFERENCE['cases'][0])
    def response(x):
        return methane_production(f._replace(temperature=f.temperature+x[0],
            respiration=f.respiration*x[1],som_respiration=f.som_respiration*x[1],
            litter_respiration=f.litter_respiration*x[1]),p,0,**flags)
    objective=lambda x:jnp.sum(response(x).methane)
    x=jnp.array([0.,1.]);derivative=jax.jit(jax.grad(objective))(x);eps=1e-4
    fd=jnp.array([(objective(x.at[k].add(eps))-objective(x.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(derivative,fd,rtol=1e-8,atol=1e-14)
    np.testing.assert_allclose(derivative[0],jnp.log(p.q10)/10.*objective(x),rtol=1e-13)
    assert jnp.isfinite(jax.grad(lambda scale:objective(jnp.array([0.,scale])))(0.))
    assert jnp.all(jax.vmap(response)(jnp.array([[0.,1.],[1.,.5]])).valid)


def test_actual_soil_respiration_to_methane_and_potential_nitrification_o2_chain():
    state,f,p=setup();mf,mp,flags=inputs(REFERENCE['cases'][0])
    def response(delta):
        soil=f._replace(soil=f.soil._replace(temperature=f.soil.temperature+delta))
        reaction=soil_reaction_sources(state,soil,p,1800.,supplemental_nitrogen=True)
        respiration=jnp.sum(reaction.carbon.respiration,axis=-1)
        # First three source paths are litter, the remaining five SOM.
        litter=jnp.sum(reaction.carbon.respiration[:,:3]*f.soil.thickness[:,None])
        som=jnp.sum(reaction.carbon.respiration[:,3:]*f.soil.thickness[:,None])
        gas=mf._replace(temperature=soil.soil.temperature,thickness=f.soil.thickness,respiration=respiration,
            som_respiration=som,litter_respiration=litter,oxygen_scalar=reaction.scalars.oxygen,
            potential_nitrification=reaction.gas.nitrification)
        return methane_production(gas,mp,0,**flags),reaction
    out,reaction=response(0.)
    assert out.valid and reaction.reaction_valid
    np.testing.assert_allclose(jnp.sum(out.scaled_respiration*out.partition),
        jnp.sum(reaction.carbon.respiration*f.soil.thickness[:,None])/12.011,rtol=1e-13)
    objective=lambda delta:jnp.sum(response(delta)[0].methane)
    derivative=jax.jit(jax.grad(objective))(0.);eps=1e-3
    np.testing.assert_allclose(derivative,(objective(eps)-objective(-eps))/(2*eps),rtol=1e-7,atol=1e-13)
    np.testing.assert_allclose(derivative,jnp.log(2.*mp.q10)/10.*objective(0.),rtol=1e-12)
    # Nitrification demand uses potential flux; competition may reduce it.
    assert jnp.any(reaction.gas.nitrification>reaction.competition.nitrification)


@pytest.mark.parametrize('field,value',[('oxygen_scalar',[-.1,.4]),('lagged_inundation',1.1),
    ('root_respiration',[-1.,0.,0.]),('thickness',[0.,.2,.3])])
def test_invalid_inputs_cannot_certify_production(field,value):
    f,p,flags=inputs(REFERENCE['cases'][0])
    assert not methane_production(f._replace(**{field:jnp.array(value)}),p,1,**flags).valid


def test_required_optional_fields_and_mapping_are_not_inferred():
    f,p,flags=inputs(REFERENCE['cases'][0])
    with pytest.raises(ValueError,match='pH'):methane_production(f._replace(ph=None),p,1,use_ph=True)
    with pytest.raises(ValueError,match='oxygen'):methane_production(f._replace(oxygen=None),p,1,anoxic_microsites=True)
    with pytest.raises(ValueError,match='fphr'):methane_production(f._replace(respiration_fraction=None),p,1,remove_cn_limitation=True)
    with pytest.raises(ValueError,match='vertical'):methane_production(f._replace(oxygen_scalar=jnp.ones(1)),p,1)


REDOX_REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/vertical_redox_reference.json').read_text())


@pytest.mark.parametrize('case',REDOX_REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_sequential_water_table_redox_memory(case):
    from gpu_ctsm.biogeochem.methane_production import update_vertical_redox_lag
    def step(old,forcing):
        jwt,dt=forcing
        proposal=update_vertical_redox_lag(old,jwt,dt,case['timescale'])
        return proposal.value,(proposal.value,proposal.valid)
    _,(values,valid)=jax.jit(lambda:jax.lax.scan(step,jnp.array(case['initial']),
        (jnp.array(case['water_tables']),jnp.array(case['timesteps']))))()
    assert jnp.all(valid)
    np.testing.assert_allclose(values,case['expected'],rtol=2e-14,atol=1e-16)


def test_redox_lag_to_production_gradient_and_invalid_memory():
    from gpu_ctsm.biogeochem.methane_production import update_vertical_redox_lag
    f,p,flags=inputs(REFERENCE['cases'][0]);old=jnp.array([.2,.4,.8])
    def objective(tau):
        lag=update_vertical_redox_lag(old,1,1800.,tau)
        return jnp.sum(methane_production(f._replace(lagged_layer_saturation=lag.value),p,1,**flags).methane)
    tau=86400.;eps=10.
    np.testing.assert_allclose(jax.grad(objective)(tau),(objective(tau+eps)-objective(tau-eps))/(2*eps),rtol=1e-7,atol=1e-18)
    for bad in [old.at[0].set(-.1),old.at[0].set(jnp.nan)]:
        assert not update_vertical_redox_lag(bad,1,1800.,tau).valid
    assert not update_vertical_redox_lag(old,1,1800.,-1.).valid
    assert not update_vertical_redox_lag(old,4,1800.,tau).valid


def test_direct_batched_production_with_per_column_parameters():
    f,p,flags=inputs(REFERENCE['cases'][0])
    forcings=jax.tree.map(lambda x:None if x is None else jnp.stack([x,x]),f,is_leaf=lambda x:x is None)
    parameters=jax.tree.map(lambda x:jnp.stack([x,x]),p)
    direct=methane_production(forcings,parameters,jnp.array([0,1]),**flags)
    mapped=jax.vmap(lambda f,p,jwt:methane_production(f,p,jwt,**flags))(forcings,parameters,jnp.array([0,1]))
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-14),direct,mapped)
