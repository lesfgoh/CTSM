import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.recharge import groundwater_recharge,advance_water_table
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics
from test_soil_column import GRID

PARAMS=SoilHydraulics(jnp.array([.45,.4,.35,.5]),jnp.array([.002,.003,.001,.004]),
    jnp.array([120.,100.,200.,90.]),jnp.array([4.,5.,3.,4.]))
VOLUME=jnp.array([.3,.35,.3,.45])
PSI=jnp.array([-300.,-200.,-250.,-150.])
IMPEDANCE=jnp.array([1.,.8,.5,1.])
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/recharge_reference.json').read_text())


def flux(depth,scale=1.):
    return groundwater_recharge(GRID,PARAMS,VOLUME,PSI*scale,IMPEDANCE,depth,1800.,
        below_soil_recharge=.0007)


@pytest.mark.parametrize('case,depth,scale',[(i,z,1.) for i,z in enumerate([0.,.025,.2,.75,1.,3.])]
    +[(6,.025,1e5),(7,.025,-1e5)])
def test_source_flux_including_clips_and_deep_passthrough(case,depth,scale):
    out=jax.jit(flux)(depth,scale)
    assert out.valid
    np.testing.assert_allclose(out.rate,REFERENCE['recharge'][case][0],rtol=1e-13,atol=1e-16)
    if case in (6,7):
        assert abs(out.unconstrained_rate)>abs(out.rate)
        np.testing.assert_allclose(abs(out.rate)*1800.,10.,atol=1e-14)


@pytest.mark.parametrize('case,depth,amount',[
    (0,.4,1.),(1,.4,-1.),(2,.4,30.),(3,.4,-80.),
    (4,3.,5.),(5,3.,-5.),(6,.025,20.),(7,.9,-100.)])
def test_source_water_table_and_explicit_unresolved_recharge(case,depth,amount):
    out=jax.jit(advance_water_table)(GRID,PARAMS,depth,amount/1800.,1800.,.02)
    np.testing.assert_allclose([out.depth,500.+out.aquifer_water_change],
        REFERENCE['table'][case],rtol=1e-13,atol=1e-13)
    assert bool(out.valid)==(case<6)
    if case<6:
        assert abs(out.unresolved_recharge)<1e-10
    else:
        assert abs(out.unresolved_recharge)>0.
    if depth<=1.:
        assert out.aquifer_water_change==0.  # never count soil water twice
    else:
        np.testing.assert_allclose(out.aquifer_water_change,amount,atol=1e-14)


def test_batches_gradients_and_boundary_handoff_rejection():
    out=jax.jit(flux)(jnp.array([.1,.4,3.]))
    assert out.rate.shape==(3,) and np.all(out.valid)
    for f,x in [(lambda z:flux(z).rate,.4),
                (lambda amount:advance_water_table(GRID,PARAMS,.4,amount/1800.,1800.,.02).depth,30.)]:
        eps=1e-5
        np.testing.assert_allclose(jax.jit(jax.grad(f))(x),(f(x+eps)-f(x-eps))/(2*eps),
            rtol=1e-7,atol=1e-10)
    out=jax.jit(advance_water_table)(GRID,PARAMS,jnp.array([.4,3.]),
        jnp.array([1.,-5.])/1800.,1800.,.02)
    assert np.all(out.valid)
    # A deep aquifer rising into soil requires a storage handoff not done here.
    assert not advance_water_table(GRID,PARAMS,1.01,.1,1800.,.02).valid
    assert not flux(-.1).valid
    assert not advance_water_table(GRID,PARAMS,.4,0.,0.,.02).valid


@pytest.mark.parametrize('case,depth,amount',[(6,.025,20.),(7,.9,-100.),(8,1.001,5.)])
def test_source_boundary_policy_preserves_depth_storage_and_diagnostic(case,depth,amount):
    source=jax.jit(lambda z,q:advance_water_table(GRID,PARAMS,z,q/1800.,1800.,.02,
                                                source_boundaries=True))(depth,amount)
    strict=advance_water_table(GRID,PARAMS,depth,amount/1800.,1800.,.02)
    assert source.valid and not strict.valid
    np.testing.assert_allclose([source.depth,500.+source.aquifer_water_change],
        REFERENCE['table'][case],rtol=1e-13,atol=1e-13)
    if case in (6,7):
        assert abs(source.unresolved_recharge)>0.
        assert source.aquifer_water_change==0.
    else:
        assert source.unresolved_recharge==0.
        assert source.depth<GRID.interfaces[-1]
        np.testing.assert_allclose(source.aquifer_water_change,amount,atol=1e-14)
