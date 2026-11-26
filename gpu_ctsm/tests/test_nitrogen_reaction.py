import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.soil_nitrogen import SoilNitrogenState
from gpu_ctsm.biogeochem.decomposition import carbon_cascade_proposal
from gpu_ctsm.biogeochem.decomposition_nitrogen import (potential_nitrogen_demand,
    NitrogenCompetitionWeights,SplitNitrogenCompetition,split_nitrogen_competition,nitrogen_reaction_proposal)
from test_decomposition_nitrogen import coefficients,REFERENCE as N_REFERENCE

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/nitrogen_reaction_reference.json').read_text())


def prepared(c):
    rates,cascade=coefficients();carbon=jnp.array(c['carbon']);organic=jnp.array(c['nitrogen'])
    state=SoilNitrogenState(organic,jnp.array(c['ammonium']),jnp.array(c['nitrate']))
    potential=potential_nitrogen_demand(carbon,organic,rates,cascade,jnp.array(c['som_cn_ratio']))
    fraction=jnp.array(c['fraction']);share=jnp.array(c['nh4_share'])
    flux=carbon_cascade_proposal(carbon,jnp.zeros_like(carbon),rates,cascade,potential.mineral_demand,fraction,c['timestep'])
    immob=potential.immobilization*fraction;nit=jnp.array(c['nitrification']);denit=jnp.array(c['denitrification'])
    comp=SplitNitrogenCompetition(fraction*share,fraction*(1.-share),immob*share,immob*(1.-share),
        jnp.array(c['plant_nh4']),jnp.array(c['plant_no3']),nit,denit,nit*6e-4,denit/2.,
        jnp.array(c['supplement']),jnp.zeros(3,dtype=jnp.int32),jnp.zeros(3,dtype=jnp.int32),jnp.array(True))
    return state,potential,flux,comp


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_n_transfers_organic_increment_and_split_mineral_update(c):
    state,potential,carbon,comp=prepared(c)
    out=jax.jit(nitrogen_reaction_proposal)(state,jnp.array(c['organic_input']),jnp.array(c['ammonium_input']),
        jnp.array(c['nitrate_input']),potential,carbon,comp,c['timestep'])
    assert out.valid
    actual=dict(donor_transfer=out.donor_transfer,organic_source=out.organic_source_increment,
        organic=out.state_after_reactions.organic,ammonium=out.state_after_reactions.ammonium,
        nitrate=out.state_after_reactions.nitrate)
    for name,values in actual.items():
        np.testing.assert_allclose(values.ravel(),c['expected'][name],rtol=1e-12,atol=1e-14,err_msg=name)
    assert jnp.all(jnp.abs(out.residual)<1e-12)
    # Denitrification's N2O is already in total denitrification.
    np.testing.assert_allclose(out.gaseous_loss,comp.denitrification+comp.n2o_nitrification,rtol=1e-14)


@pytest.mark.parametrize('carbon_only',[False,True])
def test_potential_competition_carbon_and_nitrogen_chain_mass_and_gradient(carbon_only):
    c=N_REFERENCE['cases'][0];rates,cascade=coefficients()
    carbon=jnp.array(c['carbon']);organic=jnp.array(c['nitrogen'])
    potential=potential_nitrogen_demand(carbon,organic,rates,cascade,jnp.array(c['som_cn_ratio']))
    immob=potential.immobilization
    weights=NitrogenCompetitionWeights(*(jnp.array(1.) for _ in range(6)))
    def response(scale):
        state=SoilNitrogenState(organic,immob*1800.*.2*scale,immob*1800.*.1)
        comp=split_nitrogen_competition(state.ammonium,state.nitrate,immob,jnp.zeros(3),
            immob*.1,immob*.1,jnp.ones(3),weights,1800.,carbon_only=carbon_only)
        cflux=carbon_cascade_proposal(carbon,jnp.zeros_like(carbon),rates,cascade,potential.mineral_demand,comp.fraction,1800.)
        out=nitrogen_reaction_proposal(state,jnp.zeros_like(organic),jnp.zeros(3),jnp.zeros(3),potential,cflux,comp,1800.)
        return out,cflux,comp,state
    out,cflux,comp,initial=jax.jit(response)(1.)
    assert out.valid and cflux.valid and comp.valid
    dz=jnp.array([.05,.15,.3]);dt=1800.
    old=jnp.sum(initial.organic,axis=-1)+initial.ammonium+initial.nitrate
    new=jnp.sum(out.state_after_reactions.organic,axis=-1)+out.state_after_reactions.ammonium+out.state_after_reactions.nitrate
    journal=jnp.sum((new-old+(comp.plant_uptake+out.gaseous_loss-comp.supplement)*dt)*dz)
    assert abs(journal)<1e-12
    f=lambda scale:jnp.sum(response(scale)[0].state_after_reactions.organic)
    derivative=jax.jit(jax.grad(f))(1.);eps=1e-3
    np.testing.assert_allclose(derivative,(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-7,atol=1e-10)
    if carbon_only:
        np.testing.assert_allclose(derivative,0.,atol=1e-12)
        assert jnp.any(comp.supplement>0.)
        np.testing.assert_allclose(comp.fraction,1.,rtol=1e-14)
    else:assert derivative>0.
    batch=jax.vmap(response)(jnp.array([.5,1.]))[0]
    assert jnp.all(batch.valid)


def test_incoherent_gas_and_immobilization_receipts_cannot_commit_n_state():
    c=REFERENCE['cases'][0];state,potential,carbon,comp=prepared(c)
    def propose(comp):
        return nitrogen_reaction_proposal(state,jnp.array(c['organic_input']),jnp.array(c['ammonium_input']),
            jnp.array(c['nitrate_input']),potential,carbon,comp,c['timestep'])
    assert not propose(comp._replace(n2o_nitrification=comp.nitrification*.02)).valid
    assert not propose(comp._replace(immobilization_nh4=comp.immobilization_nh4*2.)).valid
    assert not propose(comp._replace(plant_nh4=jnp.ones(3))).valid


def test_flux_proposal_validity_is_separate_from_untransported_negative_candidate():
    c=REFERENCE['cases'][0];state,potential,_,comp=prepared(c)
    state=state._replace(ammonium=jnp.full(3,1e6),nitrate=jnp.full(3,1e6))
    rates,cascade=coefficients();dt=1e8
    carbon=carbon_cascade_proposal(jnp.array(c['carbon']),jnp.zeros((3,6)),rates,cascade,
        potential.mineral_demand,jnp.array(c['fraction']),dt)
    assert carbon.flux_valid and not carbon.valid
    out=nitrogen_reaction_proposal(state,jnp.zeros((3,6)),jnp.zeros(3),jnp.zeros(3),
        potential,carbon,comp,dt)
    assert out.flux_valid and not out.valid
    assert jnp.any(out.state_after_reactions.organic<0.)
