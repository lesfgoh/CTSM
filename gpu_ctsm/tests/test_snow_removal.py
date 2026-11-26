import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_topology import SnowTopologyState
from gpu_ctsm.biogeophys.snow_removal import remove_snow_layers

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/snow_removal_reference.json').read_text())


def state(case):return SnowTopologyState(**{k:jnp.asarray(v) for k,v in case['state'].items()})


def run(case,initial=None):
    return jax.jit(remove_snow_layers)(state(case) if initial is None else initial,
        **{k:jnp.asarray(v) for k,v in case.items() if k not in ('state','expected')})


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_compiled_source_removal_and_collapse(case):
    out=run(case)
    assert out.valid
    for name,value in case['expected'].items():
        if name=='state':
            for field,data in value.items():
                np.testing.assert_allclose(getattr(out.state,field),data,rtol=1e-13,atol=1e-12)
        else:np.testing.assert_allclose(getattr(out,name),value,rtol=1e-13,atol=1e-12)
    assert abs(out.water_residual)<1e-12
    np.testing.assert_allclose(out.aerosol_residual,0.,atol=1e-20)


def test_source_receiving_temperature_radius_and_explicit_energy_defect():
    case=REFERENCE['cases'][0];initial=state(case)
    out=run(case)
    assert out.state.temperature[0]==initial.temperature[1]
    assert out.state.radius[0]==initial.radius[1]
    expected=(4188.*initial.liquid[0]+2117.27*initial.ice[0])*(initial.temperature[1]-initial.temperature[0])
    np.testing.assert_allclose(out.internal_energy_change,expected,rtol=1e-13)
    assert out.internal_energy_change!=0  # preserve, report, never repair source behavior
    collapsed=run(REFERENCE['cases'][4])
    np.testing.assert_allclose(collapsed.unresolved_enthalpy,
        2.*(2117.27*(260.-273.15)-333700.),rtol=1e-13)
    np.testing.assert_allclose(collapsed.aerosol_removed,jnp.sum(state(REFERENCE['cases'][4]).aerosol,axis=0))


def test_padding_batches_conditional_gradient_and_empty_state():
    case=REFERENCE['cases'][0];initial=state(case)
    padded=SnowTopologyState(*[jnp.where(initial.active,x,jnp.nan) for x in initial[:5]],
        jnp.where(initial.active[:,None],initial.aerosol,jnp.nan),initial.active)
    out=run(case,padded)
    assert out.valid
    response=lambda liquid:run(case,padded._replace(liquid=liquid)).internal_energy_change
    grad=jax.grad(response)(padded.liquid)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(grad[2:]==0)
    np.testing.assert_allclose(grad[0],4188.*3.,rtol=1e-13)
    batch=jax.vmap(lambda s:run(case,s))(jax.tree.map(lambda x:jnp.stack((x,x)),padded))
    assert jnp.all(batch.valid)
    empty=jax.tree.map(jnp.zeros_like,initial)
    assert run(case,empty).valid
    assert not run(case,initial._replace(active=jnp.array([False,True,False,False,False]))).valid


def test_ordered_source_topology_receipts_and_source_energy_journal():
    from gpu_ctsm.driver.snow_topology import SnowTopologyParameters,update_snow_topology
    limits=json.loads((Path(__file__).parents[1]/'fixtures/snow_division_reference.json').read_text())['cases'][0]
    parameters=SnowTopologyParameters(jnp.array([.01,.02,.05,.1,.2]),
        jnp.array(limits['bottom_maximum']),jnp.array(limits['upper_maximum']),54.)
    def apply(initial):return update_snow_topology(initial,parameters)
    for case in REFERENCE['cases'][:7]:
        initial=state(case)
        out=jax.jit(apply)(initial)
        assert out.valid
        assert abs(out.water_residual)<1e-12
        assert abs(out.energy_residual)<1e-6
        np.testing.assert_allclose(out.aerosol_residual,0.,atol=1e-20)
    # The journal distinguishes an exact port from a conservative repair.
    case=REFERENCE['cases'][0]
    out=apply(state(case))
    assert out.removal.internal_energy_change>0
    def energy_change(liquid):return apply(state(case)._replace(liquid=liquid)).removal.internal_energy_change
    analytic=jax.grad(energy_change)(state(case).liquid)[0]
    eps=1e-5;l=state(case).liquid
    fd=(energy_change(l.at[0].add(eps))-energy_change(l.at[0].add(-eps)))/(2*eps)
    np.testing.assert_allclose(analytic,fd,rtol=1e-8)
