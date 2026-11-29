"""Native complete-body references and export/gradient checks."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.nitrogen_leaching import nitrate_leaching
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/nitrate_leaching_reference.json').read_text())


def run(c,scale=1.):
    return nitrate_leaching(jnp.array(c['nitrate'])*scale,jnp.array(c['liquid']),jnp.array(c['interfaces']),
        jnp.array(c['thickness']),c['drainage'],c['surface_runoff'],c['soluble_fraction'],c['timestep'],
        movement_leaching=jnp.array(c['movement_leaching']) if c['movement'] else None,
        allow_mineral_roundoff=c.get('allow_roundoff',False))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_complete_native_leaching_and_state_update(case):
    out=jax.jit(lambda:run(case))();expected=case['expected']
    assert out.valid
    for key in ['nitrate','drainage','runoff']:
        np.testing.assert_allclose(getattr(out,key),expected[key],rtol=2e-14,atol=1e-25)
    np.testing.assert_allclose([out.total_water,out.surface_water],expected['water'],rtol=2e-14)
    receipt=jnp.sum((out.nitrate-jnp.array(case['nitrate']))*jnp.array(case['thickness'])[:3])+out.drainage_export+out.runoff_export-out.numerical_import
    assert abs(receipt)<1e-14


def test_water_from_deeper_physical_layers_controls_drainage_but_not_runoff():
    a=run(REFERENCE['cases'][0]);b=run(next(c for c in REFERENCE['cases'] if c['name']=='deep_physical_water'))
    assert b.drainage_export<a.drainage_export
    np.testing.assert_array_equal(a.runoff,b.runoff)


def test_concentration_and_water_gradients_and_batching():
    c=REFERENCE['cases'][0]
    f=lambda x:jnp.sum(run(c,x).nitrate*jnp.array([1.,2.,3.]))
    derivative=jax.jit(jax.grad(f))(1.);eps=1e-4
    np.testing.assert_allclose(derivative,(f(1+eps)-f(1-eps))/(2*eps),rtol=1e-10)
    liquid=jnp.array(c['liquid']);n=jnp.array(c['nitrate']);edges=jnp.array(c['interfaces']);dz=jnp.array(c['thickness'])
    water=lambda x:nitrate_leaching(n,liquid.at[-1].add(x),edges,dz,.002,.001,.4,1800.).drainage_export
    np.testing.assert_allclose(jax.grad(water)(0.),(water(eps)-water(-eps))/(2*eps),rtol=1e-8)
    assert jnp.all(jax.vmap(lambda x:run(c,x))(jnp.array([.5,1.,2.])).valid)


def test_dry_and_invalid_grids_are_flagged_and_shapes_rejected():
    c=REFERENCE['cases'][0]
    assert not run(dict(c,liquid=[0.]*4)).valid
    assert not run(dict(c,soluble_fraction=1.1)).valid
    assert not run(dict(c,interfaces=[0.,.02,.08,.3,2.])).valid
    assert not run(dict(c,nitrate=[-.1,.1,.2])).valid
    with pytest.raises(ValueError,match='grid'):
        nitrate_leaching(jnp.ones(3),jnp.ones(2),jnp.arange(3.),jnp.ones(2),0.,0.,.4,1800.)


@pytest.mark.parametrize('nitrate,accepted',[(-1e-13,True),(-1e-12,False),(-1e-8,False)])
def test_explicit_mineral_roundoff_boundary_and_source_clip_receipt(nitrate,accepted):
    n=jnp.array([nitrate,.6,.9]);water=jnp.array([5.,20.,40.,100.])
    edges=jnp.array([0.,.02,.08,.3,1.]);dz=jnp.diff(edges)
    strict=nitrate_leaching(n,water,edges,dz,.002,.001,.4,1800.)
    deferred=nitrate_leaching(n,water,edges,dz,.002,.001,.4,1800.,allow_mineral_roundoff=True)
    assert not strict.valid and bool(deferred.valid)==accepted
    np.testing.assert_allclose(deferred.numerical_import,-nitrate*dz[0],rtol=1e-14)
    assert abs(deferred.residual)<1e-14


def test_dry_mixing_layer_with_no_runoff_can_still_leach_at_depth():
    nitrate = jnp.array([.3, .6, .9])
    water = jnp.array([0., 0., 40., 100.])
    edges = jnp.array([0., .02, .08, .3, 1.])
    dz = jnp.diff(edges)
    result = nitrate_leaching(nitrate, water, edges, dz, .002, 0., .4, 1800.)
    assert result.valid
    assert result.surface_water == 0.
    assert result.runoff_export == 0.
    assert result.drainage_export > 0.
    assert abs(result.residual) < 1e-10
    assert not nitrate_leaching(nitrate, water, edges, dz, .002, .001, .4, 1800.).valid
