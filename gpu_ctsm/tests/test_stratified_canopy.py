"""Source-ordered multi-stratum geometry and coupled canopy mapping."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_geometry import ALL,CROWN,AREA,WIDTHS,REFERENCE
from test_vegetation_canopy import example,TRAITS,ENV
from gpu_ctsm.state.carbon import CohortPlantState,CohortCarbonPools
from gpu_ctsm.driver.vegetation_canopy import prepare_vegetation_radiation,vegetation_physiology
from gpu_ctsm.driver.vegetated_land import VegetationExchangeParameters,vegetation_boundary_properties
from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters
from gpu_ctsm.biogeophys.canopy_profiles import canopy_profiles

DENSITY=jnp.array([.02,.03])
STRATUM=jnp.array([1,0])
STATE=CohortPlantState(jnp.array([10.,15.]),CohortCarbonPools(jnp.array([[.08],[.12]]),
    jnp.full(2,.2),jnp.full(2,2.),jnp.full(2,10.),jnp.full(2,.1),jnp.full(2,.02)))


def prepare(state=STATE,*,ci=STRATUM,ids=None,strata=2,density=DENSITY,active=True):
    return prepare_vegetation_radiation(state,density,ALL,CROWN,AREA,.5,WIDTHS,
        example.OPTICS,TRAITS,ENV,height_mode=3,leaf_mode=2,
        cohort_pft=ids,cohort_stratum=ci,strata=strata,active=active)


@pytest.mark.parametrize('scale',[1.,2.])
def test_compiled_source_sequential_geometry(scale):
    state=STATE._replace(carbon=STATE.carbon._replace(leaf=STATE.carbon.leaf.at[1].multiply(scale)))
    prep=jax.jit(prepare)(state)
    assert prep.valid
    for row,cohort in enumerate([1,0]):
        g=prep.geometry;l=prep.layers
        actual=[g.height[cohort],g.crown_area[cohort],g.crown_depth[cohort],g.lai[cohort],g.sai[cohort],
            l.count[cohort],*l.total_lai[cohort],*l.total_sai[cohort],*l.exposed_lai[cohort],*l.exposed_sai[cohort],
            0. if cohort==1 else prep.aggregation.stratum_lai[0]]
        np.testing.assert_allclose(actual,REFERENCE['strata_geometry'][int(scale-1)*2+row],rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(prep.vegetated_fraction,prep.crown_fraction[1],rtol=1e-14)
    np.testing.assert_allclose(prep.aggregation.stratum_lai[1],
        prep.geometry.lai[0]*prep.crown_fraction[0]/prep.vegetated_fraction,rtol=1e-14)


def test_upper_carbon_changes_lower_geometry_and_physiology_gradient():
    def response(carbon):
        state=STATE._replace(carbon=STATE.carbon._replace(leaf=STATE.carbon.leaf.at[1,0].set(carbon)))
        prep=prepare(state)
        return jnp.array([prep.geometry.lai[0],vegetation_physiology(prep,TRAITS,ENV).canopy.cohorts.gpp[0]])
    f=jax.jit(response);eps=1e-5
    analytic=jax.jit(jax.jacrev(response))(.12)
    assert jnp.all(jnp.abs(analytic)>1e-12)
    np.testing.assert_allclose(analytic,(f(.12+eps)-f(.12-eps))/(2*eps),rtol=2e-3,atol=1e-12)


def test_stratum_mapping_attenuation_and_separate_rate_owners():
    prep=prepare(ids=jnp.array([0,0]))
    traits=TRAITS._replace(vcmax25top=jnp.array([30.,70.]))
    out=vegetation_physiology(prep,traits,ENV)
    assert out.valid
    # The same PFT in another stratum cannot own this cohort's layer rates.
    profile=canopy_profiles(prep.aggregation.total_lai[1,0],prep.aggregation.stratum_lai[0],
        30.,TRAITS.jmax25top,TRAITS.kp25top,TRAITS.leaf_n_top,TRAITS.nitrogen_decay_slope,
        TRAITS.nitrogen_decay_intercept,ENV.temperature,1.,ENV.soil_stress,TRAITS.rate_parameters,
        TRAITS.respiration_base,active=prep.active[0])
    expected=jnp.sum(profile.respiration*prep.aggregation.exposed_lai[1,0]*prep.active[0])
    expected=expected*prep.geometry.crown_area[0]*12e-9
    np.testing.assert_allclose(out.canopy.cohorts.dark_respiration[0],expected,rtol=1e-13)
    np.testing.assert_allclose(out.patch_shortwave.budget_error,0.,atol=1e-6)


def test_top_only_roughness_all_strata_width_and_tall_understory():
    # FATES explicitly permits an understory cohort taller than a top cohort.
    prep=prepare(ci=jnp.array([0,1]),density=jnp.array([.05,.005]))
    p=VegetationExchangeParameters(jnp.array([.02,.08]),jnp.array([.1,.3]),jnp.array([.6,.8]),
        .01,AerodynamicParameters(.01,.01,.01,.01))
    out=vegetation_boundary_properties(prep,p)
    assert out.valid
    np.testing.assert_allclose(out.height,prep.geometry.height[1],rtol=1e-14)
    np.testing.assert_allclose(out.roughness,.1*prep.geometry.height[0],rtol=1e-14)
    np.testing.assert_allclose(out.displacement,.6*prep.geometry.height[0],rtol=1e-14)
    area=(prep.geometry.lai+prep.geometry.sai)*prep.crown_fraction
    np.testing.assert_allclose(out.leaf_width,jnp.sum(area*jnp.array([.02,.08]))/jnp.sum(area),rtol=1e-14)
    np.testing.assert_allclose(out.exposed_lai,jnp.sum(prep.geometry.lai*prep.crown_fraction)/prep.vegetated_fraction,rtol=1e-14)


def test_stratum_index_overfull_and_padded_validation():
    assert not prepare(ci=jnp.array([2,0])).valid
    assert not prepare(ci=jnp.array([-1,0])).valid
    assert not prepare(density=jnp.array([1.,.03])).valid
    with pytest.raises(ValueError,match='integer'):
        prepare(ci=jnp.array([1.,0.]))
    # One physical stratum with a masked cohort retains the existing padding contract.
    state=jax.tree.map(lambda x:x.at[0].set(jnp.nan),STATE)
    out=prepare(state,ci=jnp.array([-1,0]),strata=1,active=jnp.array([False,True]))
    assert out.valid and jnp.all(jnp.isfinite(out.geometry.lai))
