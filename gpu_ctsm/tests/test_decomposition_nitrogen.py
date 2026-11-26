import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.decomposition import CenturyRates,CenturyCascade,carbon_cascade_proposal
from gpu_ctsm.biogeochem.decomposition_nitrogen import potential_nitrogen_demand,nitrogen_competition

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/decomposition_nitrogen_reference.json').read_text())


def coefficients():
    rates=CenturyRates(jnp.array(REFERENCE['rates']).reshape(3,6),jnp.array(True))
    cascade=CenturyCascade(jnp.array(REFERENCE['path']).reshape(3,8),
        jnp.array(REFERENCE['respiration']).reshape(3,8),jnp.array(True))
    return rates,cascade


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_potential_n_demand_and_single_mineral_competition(c):
    rates,cascade=coefficients()
    out=jax.jit(potential_nitrogen_demand)(jnp.array(c['carbon']),jnp.array(c['nitrogen']),rates,cascade,jnp.array(c['som_cn_ratio']))
    assert out.valid
    for field in ('carbon_loss','mineral_demand','immobilization','gross_mineralization'):
        np.testing.assert_allclose(getattr(out,field).ravel(),c['expected'][field],rtol=1e-12,atol=1e-16,err_msg=field)
    # Empty floating CN was undefined in Fortran and is not an oracle payload.
    defined=jnp.array(c['nitrogen'])>0.;defined=defined.at[:,3:].set(True)
    expected=jnp.array(c['expected']['cn_ratio']).reshape(3,6)
    np.testing.assert_allclose(out.cn_ratio[defined],expected[defined],rtol=1e-13)
    competition=jax.jit(lambda mineral,immob,plant:nitrogen_competition(mineral,immob,plant,
        c['timestep'],carbon_only=c['carbon_only']))(jnp.array(c['mineral_nitrogen']),out.immobilization,jnp.array(c['plant_demand']))
    assert competition.valid
    for field,reference in [('fraction','fraction'),('immobilization','actual_immobilization'),
            ('plant_uptake','plant_uptake'),('supplement','supplement')]:
        np.testing.assert_allclose(getattr(competition,field),c['expected'][reference],rtol=1e-12,atol=1e-16,err_msg=field)
    np.testing.assert_array_equal(competition.limited,c['expected']['limited'])
    carbon=carbon_cascade_proposal(jnp.array(c['carbon']),jnp.zeros((3,6)),rates,cascade,
        out.mineral_demand,competition.fraction,c['timestep'])
    assert carbon.valid
    assert jnp.all(jnp.abs(carbon.residual)<1e-12)


def test_strict_equality_empty_demand_and_carbon_only_supplement_are_source_choices():
    equality=nitrogen_competition(jnp.array([1.]),jnp.array([.001]),jnp.zeros(1),1000.)
    assert equality.valid and equality.limited[0]==1 and equality.fraction[0]==1.
    empty=nitrogen_competition(jnp.zeros(1),jnp.zeros(1),jnp.zeros(1),1800.)
    assert empty.valid and empty.fraction[0]==0. and empty.limited[0]==1
    carbon_only=nitrogen_competition(jnp.zeros(1),jnp.array([.01]),jnp.array([.02]),1800.,carbon_only=True)
    assert carbon_only.valid and carbon_only.fraction[0]==1.
    np.testing.assert_allclose(carbon_only.supplement,[.03],rtol=1e-14)


def test_n_availability_to_carbon_gradient_and_independent_column_batching():
    c=REFERENCE['cases'][0];rates,cascade=coefficients()
    stock=jnp.array(c['carbon']);nitrogen=jnp.array(c['nitrogen'])
    potential=potential_nitrogen_demand(stock,nitrogen,rates,cascade,jnp.array(c['som_cn_ratio']))
    def response(mineral):
        competition=nitrogen_competition(mineral,potential.immobilization,jnp.zeros(3),1800.)
        out=carbon_cascade_proposal(stock,jnp.zeros((3,6)),rates,cascade,potential.mineral_demand,competition.fraction,1800.)
        return jnp.sum(out.carbon_after_reactions),out.valid&competition.valid
    mineral=potential.immobilization*1800.*.5
    assert response(mineral)[1]
    f=lambda m:response(m)[0];analytic=jax.jit(jax.grad(f))(mineral)
    for i in range(3):
        eps=float(mineral[i])*.001
        numerical=(f(mineral.at[i].add(eps))-f(mineral.at[i].add(-eps)))/(2*eps)
        np.testing.assert_allclose(analytic[i],numerical,rtol=1e-6,atol=1e-7)
    assert jnp.all(analytic<0.)
    values,valid=jax.vmap(response)(jnp.stack((mineral,mineral*.5)))
    assert jnp.all(valid) and values[1]>values[0]


def test_invalid_n_pools_ratios_and_competition_inputs_cannot_enable_fluxes():
    c=REFERENCE['cases'][0];rates,cascade=coefficients()
    args=(jnp.array(c['carbon']),jnp.array(c['nitrogen']),rates,cascade,jnp.array(c['som_cn_ratio']))
    assert not potential_nitrogen_demand(args[0],-args[1],*args[2:]).valid
    assert not potential_nitrogen_demand(*args[:-1],jnp.array([0.,12.,10.])).valid
    for mineral,immob,plant,dt in [([-1.],[.01],[0.],1800.),([0.],[-.01],[0.],1800.),
            ([0.],[.01],[-.01],1800.),([0.],[.01],[0.],0.)]:
        assert not nitrogen_competition(jnp.array(mineral),jnp.array(immob),jnp.array(plant),dt).valid
