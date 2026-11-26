import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.canopy_aggregation import aggregate_canopy_layers,first_rate_owners
from gpu_ctsm.biogeophys.vegetation_geometry import VegetationLayers

CASES=json.loads((Path(__file__).parents[1]/'fixtures/canopy_aggregation_reference.json').read_text())['cases']


def evaluate(case,scale=1.,active=True):
    layers=VegetationLayers(*(jnp.array(v)*scale for v in case['layers']),jnp.array(case['count']),True)
    return aggregate_canopy_layers(layers,jnp.array(case['crown']),jnp.array(case['canopy_index']),
        jnp.array(case['pft_index']),case['vegetated_fraction'],strata=2,pfts=3,active=active)


@pytest.mark.parametrize('case',CASES[:4])
def test_compiled_source_profiles(case):
    out=jax.jit(lambda:evaluate(case))()
    assert out.valid
    for actual,key in zip(out[:5],['tlai_profile','tsai_profile','elai_profile','esai_profile','canopy_area_profile']):
        np.testing.assert_allclose(actual,case['expected'][key],atol=1e-15,rtol=1e-13)
    np.testing.assert_array_equal(out.count,[[3,2,0],[2,0,0]])
    np.testing.assert_array_equal(out.total_lai[:,2],0.)


def test_zero_cover_source_profiles_and_invalid_active_crowns():
    out=evaluate(CASES[4])
    for actual in out[:5]:np.testing.assert_array_equal(actual,0.)
    assert not out.valid  # zero footprint active cohorts are invalid driver inputs
    out=evaluate(CASES[4],active=jnp.zeros(4,bool))
    assert out.valid


def test_conservation_taper_and_parameter_gradient():
    case=CASES[1];out=evaluate(case)
    weights=jnp.array(case['crown'])/case['vegetated_fraction']
    expected=jnp.sum(jnp.array(case['layers'][0])*weights[:,None])
    np.testing.assert_allclose(jnp.sum(out.total_lai*out.canopy_area),expected,rtol=1e-14)
    assert out.canopy_area[0,0,0]>out.canopy_area[0,0,1]
    response=lambda x:jnp.sum(evaluate(case,x).total_lai*evaluate(case,x).canopy_area)
    np.testing.assert_allclose(jax.jit(jax.grad(response))(1.),expected,rtol=1e-13)


def test_masked_nan_batch_mapping_and_invalid_ids():
    case=CASES[1]
    layers=VegetationLayers(*(jnp.array(v).at[3].set(jnp.nan) for v in case['layers']),
        jnp.array(case['count']),jnp.array([True,True,True,False]))
    def run(ids):
        return aggregate_canopy_layers(layers,jnp.array(case['crown']).at[3].set(jnp.nan),
            jnp.array([0,0,0,-1]),ids,.6,strata=1,pfts=3,active=jnp.array([True,True,True,False]))
    out=jax.jit(jax.vmap(run))(jnp.array([[0,0,1,-1],[0,0,1,-1]]))
    assert jnp.all(out.valid) and jnp.all(jnp.isfinite(out.total_lai))
    assert not run(jnp.array([0,3,1,-1])).valid
    assert not run(jnp.array([0,-1,1,-1])).valid


def test_source_layerwise_rate_owners_and_batched_masks():
    ids=jnp.array([0,0,1,0])
    mask=jnp.arange(3)<jnp.array([1,3,2,2])[:,None]
    owners=jax.jit(first_rate_owners)(ids,mask)
    np.testing.assert_array_equal(owners[:2],[[0,1,1],[0,1,1]])
    np.testing.assert_array_equal(owners[2,:2],[2,2])
    np.testing.assert_array_equal(owners[3],[0,1,1])
    batch=first_rate_owners(jnp.stack([ids,ids]),jnp.stack([mask,mask]))
    np.testing.assert_array_equal(batch[0],owners)
