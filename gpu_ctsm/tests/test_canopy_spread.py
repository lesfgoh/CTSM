import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.demography.canopy_spread import canopy_spread


def test_site_spread_uses_only_woody_top_layer_absolute_patch_areas():
    area=jnp.array([[2.,20.,50.],[3.,100.,jnp.nan]])
    woody=jnp.array([[True,False,True],[True,True,False]])
    layer=jnp.array([[1,1,2],[1,2,0]])
    m=jnp.array([[True,True,True],[True,True,False]])
    out=jax.jit(canopy_spread)(.5,area,woody,layer,m,10.,.5)
    assert out.valid and out.top_woody_area==5. and out.closure==.5
    np.testing.assert_allclose(out.spread,.55)
    below=canopy_spread(.5,area,woody,layer,m,10.,.49)
    np.testing.assert_allclose(below.spread,.45)


def test_spread_bounds_and_invalid_input_rollback():
    args=(jnp.array([1.]),jnp.array([True]),jnp.array([1]),jnp.array([True]),1.)
    assert canopy_spread(.98,*args,2.).spread==1.
    assert canopy_spread(.02,*args,.5).spread==0.
    out=canopy_spread(.5,jnp.array([-1.]),*args[1:],.5)
    assert not out.valid and out.spread==.5
    derivative=jax.grad(lambda x:canopy_spread(x,*args,2.).spread)(.5)
    assert derivative==1.


def test_full_native_spread_loop_threshold_bounds_and_old_area_receipts():
    import json
    from pathlib import Path
    fixture=json.loads((Path(__file__).parents[1]/'fixtures/canopy_spread_reference.json').read_text())
    woody=jnp.array([[True,False,True],[True,False,True]])
    layers=jnp.array([[1,1,2],[1,1,2]])
    active=jnp.ones((2,3),bool)
    for row in fixture['cases']:
        initial,threshold,expected=row[:3]
        areas=jnp.asarray(row[3:]).reshape(2,3)
        out=jax.jit(canopy_spread)(initial,areas,woody,layers,active,10.,threshold)
        assert out.valid
        np.testing.assert_allclose(out.spread,expected,rtol=1e-15,atol=1e-16)
        # Native loop leaves all cohort c_area values at the OLD spread.
        native_old=jnp.array([[2.,3.,4.],[3.,4.,5.]])*(.5+.5*initial)
        np.testing.assert_array_equal(areas,native_old)
