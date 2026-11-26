"""Repeated-PFT radiation and source column-to-cohort physiology boundary."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_vegetation_canopy import example,TRAITS,ENV
from gpu_ctsm.driver.vegetation_canopy import prepare_vegetation_radiation,vegetation_physiology
from gpu_ctsm.driver.vegetated_land import VegetationExchangeParameters,vegetation_boundary_properties
from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters

OPTICS=example.OPTICS._replace(**{name:getattr(example.OPTICS,name)[:1] for name in example.OPTICS._fields[:6]})
IDS=jnp.zeros(2,jnp.int32)


def prepare(state=example.INITIAL,traits=TRAITS,active=True,ids=IDS,snow_depth=3.5):
    return prepare_vegetation_radiation(state,example.DENSITY,example.ALL,example.CROWN,
        example.AREA,.5,example.WIDTHS,OPTICS,traits,ENV,height_mode=3,leaf_mode=2,
        snow_depth=snow_depth,cohort_pft=ids,active=active)


def test_shared_column_maps_source_profiles_and_truncates_at_cohort_nv():
    prep=jax.jit(prepare)()
    out=vegetation_physiology(prep,TRAITS,ENV,tolerance_pa=1e-6)
    assert out.valid and prep.radiation_geometry.nrad.shape==(1,1)
    expected_area=jnp.sum(prep.crown_fraction[:,None]*prep.active,axis=0)/prep.vegetated_fraction
    np.testing.assert_allclose(prep.aggregation.canopy_area[0,0],expected_area,rtol=1e-13)
    mapped=prep.aggregation.exposed_lai[0,0]*prep.active
    expected=jnp.sum(out.canopy.layers.gross*mapped,axis=-1)*prep.geometry.crown_area*12e-9
    np.testing.assert_allclose(out.canopy.cohorts.gpp,expected,rtol=1e-13)
    np.testing.assert_allclose(out.canopy.patch.leaf_gpp,
        jnp.sum(out.canopy.cohorts.gpp*example.DENSITY),rtol=1e-13)
    np.testing.assert_allclose(out.patch_shortwave.budget_error,0.,atol=1e-9)
    # Physical cohort LAI differs from the source PFT profile supplied to scaling.
    assert jnp.max(jnp.abs(mapped-prep.layers.exposed_lai))>1e-4
    p=VegetationExchangeParameters(jnp.array([.04]),jnp.array([.1]),jnp.array([.67]),.01,
        AerodynamicParameters(.01,.01,.01,.01,.01,.01))
    boundary=vegetation_boundary_properties(prep,p)
    assert boundary.valid
    np.testing.assert_allclose(boundary.leaf_width,.04,rtol=1e-13)


def test_shared_pft_through_radiation_physiology_gradient():
    def response(factor):
        leaf=example.INITIAL.carbon.leaf.at[1].multiply(factor)
        state=example.INITIAL._replace(carbon=example.INITIAL.carbon._replace(leaf=leaf))
        return vegetation_physiology(prepare(state),TRAITS,ENV).canopy.patch.leaf_gpp
    f=jax.jit(response);eps=1e-4
    analytic=jax.jit(jax.grad(response))(1.)
    fd=(f(1.+eps)-f(1.-eps))/(2*eps)
    assert jnp.isfinite(analytic) and abs(analytic)>1e-12
    np.testing.assert_allclose(analytic,fd,rtol=2e-3,atol=1e-12)


def test_single_age_source_rate_mask_and_multiple_age_recomputation():
    # Supply source traversal order explicitly (tallest first).
    state=jax.tree.map(lambda x:x[::-1],example.INITIAL)
    state=state._replace(carbon=state.carbon._replace(leaf=jnp.sum(state.carbon.leaf,axis=-1,keepdims=True)))
    # Restore separate leaf ages below while retaining identical total carbon.
    def fluxes(single_age,vc):
        s=state if single_age else state._replace(carbon=state.carbon._replace(leaf=jnp.repeat(state.carbon.leaf/2.,2,axis=-1)))
        traits=TRAITS._replace(vcmax25top=jnp.array([50.,vc]))
        return vegetation_physiology(prepare(s),traits,ENV).canopy.layers.gross
    a=jax.jit(lambda v:fluxes(True,v))(30.)
    b=jax.jit(lambda v:fluxes(True,v))(70.)
    # The taller cohort owns every layer occupied by the shorter cohort.
    np.testing.assert_allclose(a,b,rtol=1e-13,atol=1e-13)
    c=jax.jit(lambda v:fluxes(False,v))(30.)
    d=jax.jit(lambda v:fluxes(False,v))(70.)
    assert jnp.max(jnp.abs(c[1]-d[1]))>1e-4


def test_bad_mapping_rejected_and_inactive_padding_ignored():
    assert not prepare(ids=jnp.array([0,1])).valid
    state=jax.tree.map(lambda x:x.at[1].set(jnp.nan),example.INITIAL)
    prep=prepare(state,active=jnp.array([True,False]),ids=jnp.array([0,-1]),snow_depth=0.)
    out=vegetation_physiology(prep,TRAITS,ENV)
    assert out.valid and out.canopy.cohorts.gpp[1]==0.
