import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.decomposition_nitrogen import NitrogenCompetitionWeights,split_nitrogen_competition,potential_nitrogen_demand
from gpu_ctsm.biogeochem.decomposition import carbon_cascade_proposal
from test_decomposition_nitrogen import coefficients,REFERENCE as N_REFERENCE

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/split_nitrogen_reference.json').read_text())


def inputs(c):
    return tuple(jnp.array(c[name]) for name in ('ammonium','nitrate','potential_immobilization',
        'plant_demand','potential_nitrification','potential_denitrification','n2_n2o_ratio'))+\
        (NitrogenCompetitionWeights(*(jnp.array(x) for x in c['weights'])),c['timestep'])


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_main_century_non_fun_split_n_competition(c):
    out=jax.jit(lambda *args:split_nitrogen_competition(*args,carbon_only=c['carbon_only']))(*inputs(c))
    assert out.valid
    for name,reference in c['expected'].items():
        np.testing.assert_allclose(getattr(out,name),reference,rtol=1e-12,atol=1e-16,err_msg=name)
    assert jnp.all(out.fraction<=1.+1e-14)
    np.testing.assert_allclose(out.n2o_nitrification,out.nitrification*6e-4,rtol=1e-14)


def test_split_supply_to_carbon_chain_gradient_and_batching():
    c=N_REFERENCE['cases'][0];rates,cascade=coefficients()
    carbon=jnp.array(c['carbon']);nitrogen=jnp.array(c['nitrogen'])
    potential=potential_nitrogen_demand(carbon,nitrogen,rates,cascade,jnp.array(c['som_cn_ratio']))
    immob=potential.immobilization
    weights=NitrogenCompetitionWeights(*(jnp.array(1.) for _ in range(6)))
    def response(scale):
        competition=split_nitrogen_competition(immob*1800.*.2*scale,immob*1800.*.1,immob,
            jnp.zeros(3),immob*.1,immob*.1,jnp.ones(3),weights,1800.)
        out=carbon_cascade_proposal(carbon,jnp.zeros_like(carbon),rates,cascade,
            potential.mineral_demand,competition.fraction,1800.)
        return jnp.sum(out.carbon_after_reactions),competition.valid&out.valid
    assert response(1.)[1]
    f=lambda s:response(s)[0];derivative=jax.jit(jax.grad(f))(1.);eps=1e-3
    np.testing.assert_allclose(derivative,(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-7,atol=1e-9)
    assert derivative<0.
    values,valid=jax.vmap(response)(jnp.array([.5,1.]))
    assert jnp.all(valid) and values[0]>values[1]


def test_newly_nitrified_nitrate_is_not_reused_by_same_step_competition():
    weights=NitrogenCompetitionWeights(*(jnp.array(1.) for _ in range(6)))
    out=split_nitrogen_competition(jnp.ones(1),jnp.zeros(1),jnp.ones(1)*1e-6,jnp.zeros(1),
        jnp.ones(1)*1e-6,jnp.ones(1)*1e-6,jnp.ones(1),weights,1800.)
    assert out.valid and out.nitrification[0]>0.
    assert out.denitrification[0]==0. and out.immobilization_no3[0]==0.


def test_invalid_stocks_weights_and_emission_ratios_do_not_become_valid_fluxes():
    args=inputs(REFERENCE['cases'][0])
    assert not split_nitrogen_competition(-jnp.ones(3),*args[1:]).valid
    assert not split_nitrogen_competition(*args[:6],-jnp.ones(3),*args[7:]).valid
    zero=NitrogenCompetitionWeights(*(jnp.array(0.) for _ in range(6)))
    assert not split_nitrogen_competition(*args[:7],zero,args[8]).valid
    assert not split_nitrogen_competition(*args,nitrification_n2o_fraction=2.).valid
