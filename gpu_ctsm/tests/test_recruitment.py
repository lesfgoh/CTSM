import json
from pathlib import Path
import pytest
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_vegetated_land import coupled as host
from gpu_ctsm.demography.seeds import DefaultSeedBank
from gpu_ctsm.demography.recruitment import default_recruitment,recruitment_budget,recruit_phenology
from gpu_ctsm.biogeochem.turnover import carbon_total


@pytest.mark.parametrize('case',range(1,9))
def test_recruit_count_and_initial_phenology_match_compiled_native_bodies(case):
    expected=json.loads((Path(__file__).parents[1]/'fixtures/recruitment_reference.json').read_text())['cases'][case-1]
    phenotype=recruit_phenology(min(case,4),1,.25,.4,.2)
    assert phenotype.valid
    np.testing.assert_allclose(jnp.array(phenotype.state),expected[:4],rtol=1e-14)
    stock={5:1.25e-13,6:.625e-13,7:2.5e-13}.get(case,.01)
    cost=1e-30 if case==8 else .125
    budget=jax.jit(recruitment_budget)(jnp.array([stock]),jnp.array([cost]),1.)
    assert budget.valid
    np.testing.assert_allclose([budget.number[0],budget.remaining[0]],expected[4:6],rtol=1e-14)


def run(height=jnp.array([1.,2.])):
    seed=DefaultSeedBank(jnp.array([[.1,.2]]),jnp.array([[.01,.02]]))
    return default_recruitment(seed,1.,height,jnp.array([1.,1.5]),host.ALL,
        jnp.array([1,4]),2,jnp.array([1.,.5]),jnp.array([.3,.4]),jnp.array([.1,.2]),
        leaf_age_capacity=3,height_mode=3,leaf_mode=2,wood_mode=3)


def test_default_recruits_use_actual_allometry_and_debit_germinated_mass():
    out=jax.jit(run)()
    assert out.valid and jnp.all(out.active)
    assert jnp.all(out.plants.carbon.leaf[:,0]>0.)
    np.testing.assert_allclose(out.seeds.germinated,0.,atol=1e-16)
    np.testing.assert_allclose(out.number*carbon_total(out.plants.carbon),[.01,.02],rtol=1e-13)
    np.testing.assert_array_equal(out.plants.carbon.leaf[:,1:],0.)
    np.testing.assert_array_equal(out.plants.carbon.reproduction,0.)
    np.testing.assert_allclose(out.plants.phenology.leaf_elongation,[1.,.5])
    np.testing.assert_allclose(out.plants.phenology.root_elongation,[1.,.8])
    np.testing.assert_allclose(out.plants.phenology.stem_elongation,[1.,.9])
    assert jnp.all(jnp.abs(out.carbon_residual)<1e-12)


def test_creation_threshold_leaves_tiny_mass_in_seed_bank_and_inactive_cost_is_ignored():
    stock=jnp.array([1.25e-13,2.5e-13,.03])
    out=recruitment_budget(stock,jnp.array([.125,.125,jnp.nan]),1.,use_pft=jnp.array([True,True,False]))
    assert out.valid
    np.testing.assert_array_equal(out.active,[False,True,False])
    index=jnp.array([0,2])
    np.testing.assert_array_equal(out.remaining[index],stock[index])
    assert out.remaining[1]==0.


def test_recruit_phenology_native_cold_and_drought_initialization():
    out=recruit_phenology(jnp.array([1,2,3,4]),1,jnp.array([1.,1.,0.,.25]),jnp.full(4,.4),jnp.full(4,.2))
    assert jnp.all(out.valid)
    np.testing.assert_array_equal(out.state.status,[2,1,1,2])
    np.testing.assert_allclose(out.state.leaf_elongation,[1.,0.,0.,.25])
    np.testing.assert_allclose(out.state.root_elongation,[1.,.6,.6,.7])
    np.testing.assert_allclose(out.state.stem_elongation,[1.,.8,.8,.85])


def test_recruit_count_trait_gradient_matches_finite_difference():
    def value(height):return jnp.sum(run(jnp.array([height,2.])).number)
    derivative=jax.jit(jax.grad(value))(1.);epsilon=1e-4
    np.testing.assert_allclose(derivative,(value(1.+epsilon)-value(1.-epsilon))/(2*epsilon),rtol=2e-7)
    assert derivative<0.


def test_recruit_construction_rejects_implicit_pft_geometry_capacity():
    with pytest.raises(ValueError,match='per-PFT'):
        run(jnp.array(1.))


def test_source_default_recruits_supply_fresh_crowns_and_zero_mortality_for_insertion():
    from gpu_ctsm.driver.source_demography import prepare_default_patch_recruits
    from gpu_ctsm.driver.source_disturbance import initialize_source_cohort_memory
    from gpu_ctsm.demography.cohorts import empty_cohort_inventory, insert_recruits
    from test_patch_pair import inputs

    patch, _ = inputs()
    memory = initialize_source_cohort_memory(4)
    cohorts = empty_cohort_inventory(4, 3, 2, extra=memory)
    patch = patch._replace(area=jnp.array(1.), cohorts=cohorts)
    seeds = DefaultSeedBank(jnp.array([[.1, .2]]), jnp.array([[.01, .02]]))

    def update(bank):
        recruits, height, layer, ratio, extra, canopy = prepare_default_patch_recruits(
            patch, bank, jnp.array([1., 2.]), jnp.array([1., 1.5]),
            jnp.ones(2), host.ALL, host.CROWN, .5, jnp.array([1, 4]),
            2, jnp.array([1., .5]), jnp.array([.3, .4]), jnp.array([.1, .2]),
            height_mode=3, leaf_mode=2, wood_mode=3)
        inserted = insert_recruits(cohorts, bank, recruits, height, layer, ratio,
                                   patch.area, extra=extra)
        return inserted, canopy, recruits.number

    out, crowns, number = jax.jit(update)(seeds)
    assert out.valid and out.inserted == 2
    np.testing.assert_allclose(number, run().number, rtol=1e-13)
    assert jnp.all(crowns > 0.)
    active = out.inventory.active
    assert jnp.all(out.inventory.canopy_layer[active] == 1)
    assert jnp.all(out.inventory.memory.extra.mortality.total[active] == 0.)
    assert not jnp.any(out.inventory.memory.extra.mortality_initialized[active])
