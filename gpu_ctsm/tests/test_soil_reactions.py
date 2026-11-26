"""Source ordering, independent C/N receipts and connected reaction gradients."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.soil_nitrogen import SoilNitrogenState
from gpu_ctsm.state.soil_biogeochemistry import SoilBiogeochemistryState
from gpu_ctsm.driver.soil_reactions import SoilReactionForcing,SoilReactionParameters,soil_reaction_sources
from gpu_ctsm.biogeochem.decomposition_scalars import DecompositionScalarParameters
from gpu_ctsm.biogeochem.decomposition_nitrogen import NitrogenCompetitionWeights
from gpu_ctsm.biogeochem.decomposition import fates_litter_pool_flux
from test_nitrification import inputs as gas_inputs,REFERENCE as GAS_REFERENCE
from test_decomposition_nitrogen import REFERENCE as N_REFERENCE


def setup():
    gas=gas_inputs(GAS_REFERENCE['cases'][0]);case=N_REFERENCE['cases'][0]
    state=SoilBiogeochemistryState(jnp.array(case['carbon']),SoilNitrogenState(
        jnp.array(case['nitrogen']),jnp.array([1e-5,2e-5,1e-5]),jnp.array([2e-5,1e-5,1e-5])))
    forcing=SoilReactionForcing(gas[5],gas[8],jnp.array([.025,.125,.35]),jnp.zeros((3,3)),
        jnp.zeros((3,3)),jnp.zeros(3),jnp.zeros(3),decomposition_oxygen_stress=jnp.array([.8,.9,1.]))
    parameters=SoilReactionParameters(DecompositionScalarParameters(2.,4.,-15.,-.01,.5,.1),
        jnp.array([.04,.1,.1,1.,10.,100.]),jnp.array([.55,.5,.4,.55,.55,.55]),jnp.array([0.,50.,100.]),
        gas[6],gas[7],NitrogenCompetitionWeights(*(jnp.array(1.) for _ in range(6))),jnp.array([10.,12.,10.]),365.)
    return state,forcing,parameters


@pytest.mark.parametrize('supplemental',[False,True])
def test_connected_c12_pipeline_source_order_and_carbon_nitrogen_journals(supplemental):
    state,forcing,params=setup()
    out=jax.jit(lambda state:soil_reaction_sources(state,forcing,params,1800.,supplemental_nitrogen=supplemental))(state)
    assert out.flux_valid and out.reaction_valid
    np.testing.assert_array_equal(out.scalars.oxygen,forcing.decomposition_oxygen_stress)
    np.testing.assert_allclose(out.potential_respiration,
        jnp.sum(out.cascade.respiration*out.potential_nitrogen.carbon_loss,axis=-1),rtol=1e-13)
    np.testing.assert_allclose(out.gas.co2_production,out.potential_respiration*1000./out.gas.wet_bulk_density*86400.,rtol=1e-13)
    actual_hr=jnp.sum(out.carbon.respiration,axis=-1)
    if supplemental:
        np.testing.assert_allclose(out.competition.fraction,1.,rtol=1e-14)
        assert jnp.any(out.competition.supplement>0.)
    else:
        assert jnp.any(out.competition.fraction<1.)
        assert out.potential_respiration.sum()>actual_hr.sum()
    dz=forcing.soil.thickness
    carbon_journal=jnp.sum((out.state_after_reactions.carbon-state.carbon)*dz[:,None])+jnp.sum(actual_hr*1800.*dz)
    assert abs(carbon_journal)<1e-11
    old_n=jnp.sum(state.nitrogen.organic,axis=-1)+state.nitrogen.ammonium+state.nitrogen.nitrate
    new_n=jnp.sum(out.state_after_reactions.nitrogen.organic,axis=-1)+out.state_after_reactions.nitrogen.ammonium+out.state_after_reactions.nitrogen.nitrate
    nitrogen_journal=jnp.sum((new_n-old_n+(out.nitrogen.gaseous_loss-out.competition.supplement)*1800.)*dz)
    assert abs(nitrogen_journal)<1e-12


def test_new_litter_and_mineral_imports_enter_after_competition():
    state,forcing,params=setup()
    run=jax.jit(lambda f:soil_reaction_sources(state,f,params,1800.,supplemental_nitrogen=False))
    base=run(forcing)
    added=forcing._replace(carbon_litter=jnp.arange(9,dtype=float).reshape(3,3)*1e-6,
        nitrogen_litter=jnp.arange(9,dtype=float).reshape(3,3)*1e-8,
        ammonium_import=jnp.full(3,.1),nitrate_import=jnp.full(3,.1))
    out=run(added)
    assert out.flux_valid and out.reaction_valid
    jax.tree.map(np.testing.assert_array_equal,out.competition,base.competition)
    np.testing.assert_array_equal(out.potential_respiration,base.potential_respiration)
    np.testing.assert_allclose(out.carbon.source_increment-base.carbon.source_increment,
        fates_litter_pool_flux(added.carbon_litter)*1800.,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(out.nitrogen.organic_source_increment-base.nitrogen.organic_source_increment,
        fates_litter_pool_flux(added.nitrogen_litter)*1800.,rtol=1e-12,atol=1e-14)


def test_temperature_to_gas_competition_and_c_n_candidate_gradient():
    state,forcing,params=setup()
    def response(delta):
        f=forcing._replace(soil=forcing.soil._replace(temperature=forcing.soil.temperature+delta))
        return soil_reaction_sources(state,f,params,1800.,supplemental_nitrogen=True)
    baseline=response(0.);assert baseline.reaction_valid
    f=lambda delta:jnp.sum(response(delta).state_after_reactions.carbon)
    derivative=jax.jit(jax.grad(f))(0.);eps=1e-3
    np.testing.assert_allclose(derivative,(f(eps)-f(-eps))/(2*eps),rtol=1e-7,atol=1e-9)
    np.testing.assert_allclose(derivative,-jnp.log(2.)/10.*jnp.sum(baseline.carbon.respiration)*1800.,rtol=1e-12)
    assert derivative<0.
    batch=jax.vmap(response)(jnp.array([0.,.1]))
    assert jnp.all(batch.reaction_valid)


def test_invalid_upstream_oxygen_propagates_and_original_state_is_immutable():
    state,forcing,params=setup()
    bad=forcing._replace(oxygen=forcing.oxygen._replace(concentration=jnp.full(3,jnp.nan)))
    out=soil_reaction_sources(state,bad,params,1800.,supplemental_nitrogen=True)
    assert not out.flux_valid and not out.reaction_valid
    with pytest.raises(ValueError,match='mapping'):
        soil_reaction_sources(state,forcing._replace(depth=jnp.ones(2)),params,1800.,supplemental_nitrogen=True)
    with pytest.raises(ValueError,match='oxygen stress'):
        soil_reaction_sources(state,forcing._replace(decomposition_oxygen_stress=None),params,1800.,supplemental_nitrogen=True)
    np.testing.assert_array_equal(state.carbon,N_REFERENCE['cases'][0]['carbon'])


def test_source_methane_off_control_disables_both_anoxia_paths():
    state,forcing,params=setup()
    forcing=forcing._replace(oxygen=None,decomposition_oxygen_stress=None)
    out=jax.jit(lambda:soil_reaction_sources(state,forcing,params,1800.,
        supplemental_nitrogen=True,use_methane=False))()
    assert out.reaction_valid
    np.testing.assert_array_equal(out.scalars.oxygen,jnp.ones(3))
    np.testing.assert_array_equal(out.gas.anoxia.fraction,jnp.zeros(3))
    np.testing.assert_array_equal(out.gas.denitrification,jnp.zeros(3))
