import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.vegetation_geometry import (CrownParameters,LeafAreaParameters,
    cohort_geometry,vegetation_layers,leaf_area_index)
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters
from gpu_ctsm.biogeochem.growth import GrowthAllometry
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/geometry_reference.json').read_text())
ALL=GrowthAllometry(HeightParameters(1.1,.6,0.,30.),LeafParameters(.1,.8,.2,.6,2.,.02,30.),
    WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1),.6,0.,1.,1.,1.,1.2,.5)
CROWN=CrownParameters(.5,1.,.1,.5,1.2)
AREA=LeafAreaParameters(.04,.00963,2.43,.1)
WIDTHS=jnp.array([.5,1.,2.])


def geometry_case(i,carbon=None,diameter=None):
    mode,config=(i//4+1,i%4) if i<20 else (2,0)
    d=40. if config==1 else 10.
    c=20. if config==2 else 0. if config==3 else .12
    if carbon is not None:c=carbon
    if diameter is not None:d=diameter
    p=ALL._replace(crown_reduction=.25 if config==1 else 0.,stem_elongation=.5 if config==3 else 1.)
    crown=CROWN._replace(depth_p1=.2 if i==20 else 2.) if i>=20 else CROWN
    state=CohortPlantState(d,CohortCarbonPools(jnp.array([c]),.2,2.,10.,.1,.02))
    geo=cohort_geometry(state,p,crown,AREA,.5,50.,3.5,height_mode=3,leaf_mode=mode,
        depth_mode=2 if i>=20 else 1,lai_above=2. if config==1 else 0.)
    return geo,vegetation_layers(geo,WIDTHS,4. if config==3 else 0.)


@pytest.mark.parametrize('i',range(22))
def test_source_crown_lai_sai_caps_depth_and_profiles(i):
    geo,layers=jax.jit(lambda:geometry_case(i))()
    assert geo.valid and layers.valid
    values=[geo.height,geo.crown_area,geo.crown_depth,geo.lai,geo.sai,layers.count,
        *layers.total_lai,*layers.total_sai,*layers.exposed_lai,*layers.exposed_sai]
    np.testing.assert_allclose(values,REFERENCE['geometry'][i],rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(layers.total_lai.sum(),geo.lai,atol=1e-13)
    np.testing.assert_allclose(layers.total_sai.sum(),geo.sai,atol=1e-13)
    assert jnp.all(layers.exposed_lai<=layers.total_lai)


@pytest.mark.parametrize('i',[0,1,2,4,5,8,12,16,20,21])
def test_geometry_gradients_through_carbon_and_diameter(i):
    c=20. if i<20 and i%4==2 else .12
    d=40. if i<20 and i%4==1 else 10.
    f=lambda x:jnp.array([geometry_case(i,x[0],x[1])[0].lai,
        geometry_case(i,x[0],x[1])[0].sai,geometry_case(i,x[0],x[1])[0].crown_area])
    x=jnp.array([c,d]);eps=1e-5
    numerical=jnp.stack([(f(x+jnp.eye(2)[k]*eps)-f(x-jnp.eye(2)[k]*eps))/(2*eps) for k in range(2)],axis=-1)
    np.testing.assert_allclose(jax.jit(jax.jacrev(f))(x),numerical,rtol=2e-6,atol=1e-8)


def test_zero_leaves_prefix_boundaries_capacity_and_masking():
    geo,_=geometry_case(0)
    exact=geo._replace(lai=jnp.asarray(.5),sai=jnp.asarray(0.))
    assert vegetation_layers(exact,WIDTHS).count==1
    assert vegetation_layers(exact._replace(lai=0.),WIDTHS).count==0
    assert not vegetation_layers(exact._replace(lai=4.),WIDTHS).valid
    masked=jax.tree.map(lambda x:jnp.array([x,jnp.nan]),geo)
    masked=masked._replace(valid=jnp.array([True,False]))
    layers=jax.jit(vegetation_layers)(masked,WIDTHS,active=jnp.array([True,False]))
    assert jnp.all(layers.valid) and layers.count[1]==0
    np.testing.assert_array_equal(layers.exposed_lai[1],0.)
    assert not leaf_area_index(-.1,1.,.02,AREA,50.).valid
    assert not leaf_area_index(.1,0.,.02,AREA,50.).valid


def test_masked_parameter_payloads_and_invalid_leaf_age_pools():
    batch=lambda tree:jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),tree)
    state=CohortPlantState(jnp.array([10.,jnp.nan]),CohortCarbonPools(
        jnp.array([[.12],[jnp.nan]]),jnp.array([.2,jnp.nan]),jnp.array([2.,jnp.nan]),
        jnp.array([10.,jnp.nan]),jnp.array([.1,jnp.nan]),jnp.array([.02,jnp.nan])))
    out=jax.jit(lambda s:cohort_geometry(s,batch(ALL),batch(CROWN),batch(AREA),.5,50.,3.5,
        height_mode=3,leaf_mode=2,active=jnp.array([True,False])))(state)
    assert jnp.all(out.valid) and out.lai[1]==0. and out.crown_area[1]==0.
    bad=CohortPlantState(10.,CohortCarbonPools(jnp.array([-.1,.2]),.2,2.,10.,.1,.02))
    assert not cohort_geometry(bad,ALL,CROWN,AREA,.5,50.,3.5,height_mode=3,leaf_mode=2).valid
