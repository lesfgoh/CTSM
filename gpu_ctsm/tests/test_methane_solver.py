"""Native face/matrix/solve/safeguard parity and gas inventory checks."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_solver import gas_diffusion_step
from test_methane_diffusion import run as phase_inputs,REFERENCE as PHASE
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_solver_reference.json').read_text())


def inputs(c):
    phase_case=next(p for p in PHASE['cases'] if p['name']==c['phase_case'])
    phase,d,surface=phase_inputs(phase_case)
    return phase,d._replace(value=d.value*c.get('diffusivity_scale',1.)),surface


def run(c):
    phase,d,conductance=inputs(c)
    return gas_diffusion_step(phase,d,conductance,jnp.array(c['thickness']),c['surface_thickness'],
        jnp.array(c['source']),c['timestep'],c['water_table_layer'],saturated=c['saturated'])


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_native_faces_bands_rhs_solve_and_safeguards(case):
    out=jax.jit(lambda:run(case))();e=case['expected']
    assert bool(out.valid)==e['balance_valid']
    for key in ['lower_face','upper_face','lower','diagonal','upper','rhs','raw_relative','concentration']:
        np.testing.assert_allclose(getattr(out,key),e[key],rtol=3e-12,atol=1e-13,err_msg=key)
    np.testing.assert_allclose(out.raw_surface_flux[0],e['flux'][0],rtol=3e-12,atol=1e-15)
    np.testing.assert_allclose(out.surface_flux[0],e['flux'][2],rtol=3e-12,atol=1e-15)
    np.testing.assert_allclose(out.native_methane_residual,e['flux'][3],rtol=1e-5,atol=3e-15)
    assert jnp.max(jnp.abs(out.matrix_residual))<1e-10
    if out.valid:assert jnp.max(jnp.abs(out.mass_residual))<1e-9
    else:assert abs(out.native_methane_residual)>=1e-8


def test_separate_native_positivity_and_oxygen_cap_receipts():
    negative=run(next(c for c in REFERENCE['cases'] if c['name']=='large_negative_source_safeguards'))
    assert negative.valid and negative.methane_positivity_mass>0. and negative.oxygen_correction_mass>0.
    assert jnp.all(negative.concentration>=0.)
    upper=run(next(c for c in REFERENCE['cases'] if c['name']=='large_oxygen_source_cap'))
    assert upper.valid and upper.oxygen_correction_mass<0.
    np.testing.assert_allclose(upper.concentration[:,1],8.6,rtol=1e-14)


def test_independent_depth_weighted_gas_journals():
    for c in REFERENCE['cases']:
        out=run(c);phase,_,_=inputs(c);h=jnp.array([c['surface_thickness'],*c['thickness']])
        change=jnp.sum((out.concentration-phase.relative[1:]*phase.capacity)*h[:,None],axis=0)
        source=jnp.sum(jnp.array(c['source'])*h[:,None],axis=0)*c['timestep']
        receipt=change+out.surface_flux*c['timestep']-source+jnp.array([0. if out.valid else out.scheme_exchange[0],out.scheme_exchange[1]-out.oxygen_correction_mass])
        np.testing.assert_allclose(receipt,0.,atol=1e-9)
    saturated=run(next(c for c in REFERENCE['cases'] if c['name']=='inundated_surface_water'))
    assert jnp.any(jnp.abs(saturated.scheme_exchange)>0.)


def test_temperature_to_phase_diffusivity_matrix_and_final_stock_gradient():
    from test_methane_diffusion import inputs as physical_inputs
    from gpu_ctsm.biogeochem.methane_diffusion import gas_phase_partition,soil_gas_diffusivity,gas_surface_conductance
    c=PHASE['cases'][0];soil,p,snow=physical_inputs(c)
    def response(delta):
        f=soil._replace(temperature=soil.temperature+delta)
        phase=gas_phase_partition(jnp.array(c['concentration']),jnp.array(c['surface_concentration']),jnp.array(c['atmosphere']),f,1)
        d=soil_gas_diffusivity(f,phase,p,1);conductance=gas_surface_conductance(f,snow,p,.01)
        return gas_diffusion_step(phase,d,conductance,f.thickness,.05,jnp.zeros((4,2)),1800.,1)
    f=lambda delta:jnp.sum(response(delta).concentration*jnp.arange(8.).reshape(4,2))
    derivative=jax.jit(jax.grad(f))(0.);eps=1e-3
    np.testing.assert_allclose(derivative,(f(eps)-f(-eps))/(2*eps),rtol=1e-6,atol=1e-9)
    assert jnp.isfinite(derivative) and abs(derivative)>1e-7
    assert jnp.all(jax.vmap(response)(jnp.array([0.,.1])).valid)


def test_invalid_transport_parameters_cannot_certify_state_update():
    c=REFERENCE['cases'][0];phase,d,conductance=inputs(c)
    assert not gas_diffusion_step(phase,d,conductance,jnp.array(c['thickness']),.05,jnp.zeros((4,2)),0.,1).valid
    assert not gas_diffusion_step(phase,d,conductance,jnp.array(c['thickness']),.05,jnp.full((4,2),jnp.nan),1800.,1).valid
    with pytest.raises(ValueError,match='mapping'):
        gas_diffusion_step(phase,d,conductance,jnp.array(c['thickness']),.05,jnp.zeros((3,2)),1800.,1)


def test_native_saturated_henry_mismatch_rejection_is_not_silently_repaired():
    case=next(c for c in REFERENCE['cases'] if c['name']=='source_balance_rejects_saturated_Henry_mismatch')
    out=run(case)
    assert not out.valid and abs(out.native_methane_residual)>1e-8
    assert out.methane_balance_adjustment==0.
    np.testing.assert_allclose(out.native_methane_residual+out.scheme_exchange[0],0.,atol=1e-12)
