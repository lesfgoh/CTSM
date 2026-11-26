import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeochem.phenology_memory import cold_site_phenology
from gpu_ctsm.biogeochem.site_phenology import SitePhenologyParameters
from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters
from gpu_ctsm.biogeochem.growth import growth_targets
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.driver.phenology import prepare_site_phenology_day,cohort_phenology_from_site
from test_growth import case as growth_case


def setup():
    plant,allometry,_,_,modes=growth_case(0)
    modes={k:v for k,v in modes.items() if k!='regeneration_model'}
    plant=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x),jnp.asarray(x))),plant)
    plant=plant._replace(phenology=CohortPhenologyState(jnp.full(3,2),jnp.ones(3),jnp.ones(3),jnp.ones(3)))
    site=cold_site_phenology(2,1).state._replace(model_date=jnp.array(199,jnp.int32),
        temperature_memory=jnp.full(10,20.),liquid_memory=jnp.full((2,10),.3),
        cold_on_date=jnp.array(50,jnp.int32),cold_off_date=jnp.array(100,jnp.int32),
        drought_on_date=jnp.full(2,50,jnp.int32),drought_off_date=jnp.full(2,150,jnp.int32))
    p=SitePhenologyParameters(10.,0.,-.01,10.,5.,30.,2.,jnp.array([4,1]),
        jnp.array([.1,.1]),jnp.array([.4,.4]),jnp.full(2,30.),jnp.array([[1.,0.,0.],[1.,0.,0.]]))
    cp=CohortPhenologyParameters(jnp.array([4,1]),True,.5,.5,0.,1.)
    def targets(d,el,er,es,active):
        return growth_targets(d,allometry._replace(leaf_elongation=el,root_elongation=er,
            stem_elongation=es),active=active,**modes)
    return plant,site,p,cp,targets


def site_day(site,p,liquid):
    return prepare_site_phenology_day(site,10.,200,p,jnp.array([300.,299.]),jnp.array([1.,.5]),
        jnp.array([.3,liquid,liquid]),jnp.full(3,300.),jnp.full(3,-1000.),
        jnp.array([[.1,.4,.5],[.2,.3,.5]]),3)


def test_memory_to_environment_to_repeated_cohorts_and_conservation():
    plant,site,p,cp,targets=setup()
    def run(liquid):
        day=site_day(site,p,liquid)
        return day,cohort_phenology_from_site(plant,day,jnp.array([0,1,0]),cp,targets)
    day,cohort=jax.jit(run)(.1)
    assert day.valid and jnp.all(cohort.valid)
    assert day.state.model_date==200
    np.testing.assert_array_equal(cohort.plan.state.status,[3,2,3])
    assert cohort.fluxes.litter.leaf[0].sum()>0. and cohort.fluxes.litter.leaf[1].sum()==0.
    np.testing.assert_allclose(cohort.fluxes.pools.leaf[0],cohort.fluxes.pools.leaf[2],rtol=1e-13)
    assert jnp.all(jnp.abs(cohort.fluxes.residual)<1e-10)
    f=lambda liquid:jnp.sum(run(liquid)[1].fluxes.pools.leaf)
    derivative=jax.jit(jax.grad(f))(.1);eps=1e-5
    np.testing.assert_allclose(derivative,(f(.1+eps)-f(.1-eps))/(2*eps),rtol=1e-9,atol=1e-10)
    assert derivative>0.


def test_invalid_site_and_pft_mapping_propagate_to_carbon_proposals():
    plant,site,p,cp,targets=setup();day=site_day(site,p,.1)
    unknown=cohort_phenology_from_site(plant,day,jnp.array([0,1,4]),cp,targets)
    assert not unknown.valid[2] and not unknown.fluxes.valid[2]
    wrong=cohort_phenology_from_site(plant,day,jnp.array([0,1,0]),cp._replace(habit=jnp.array([1,1])),targets)
    assert not wrong.valid[0] and not wrong.valid[2]
    invalid=day._replace(valid=jnp.asarray(False))
    rejected=cohort_phenology_from_site(plant,invalid,jnp.array([0,1,0]),cp,targets)
    assert not jnp.any(rejected.valid) and not jnp.any(rejected.fluxes.valid)
