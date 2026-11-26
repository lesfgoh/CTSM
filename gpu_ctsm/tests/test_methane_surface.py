"""Native virtual surface oxidation, old/new geometry and resource checks."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_surface import SurfaceGasState,SurfaceMethaneSoil,surface_gas_sources,surface_oxidation
from gpu_ctsm.biogeochem.methane_oxidation import MethaneOxidationParameters
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_surface_reference.json').read_text())


def inputs(c):
    state=SurfaceGasState(*(jnp.array(c[k]) for k in SurfaceGasState._fields))
    soil=SurfaceMethaneSoil(*(jnp.array(c[k]) for k in SurfaceMethaneSoil._fields))
    params=MethaneOxidationParameters(*(jnp.array(c[k]) for k in MethaneOxidationParameters._fields))
    return state,soil,params


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_native_surface_oxidation_resizing_and_competition(case):
    state,soil,p=inputs(case)
    out=jax.jit(lambda state:surface_gas_sources(state,soil,p,case['bubbles'],case['timestep'],saturated=case['saturated']))(state)
    expected=case['expected']
    assert bool(out.valid)==expected['valid']
    np.testing.assert_allclose(out.state,expected['state'],rtol=2e-14,atol=1e-22)
    np.testing.assert_allclose([out.potential.methane,out.potential.oxygen],expected['potential'],rtol=2e-13,atol=1e-22)
    np.testing.assert_allclose([out.methane_oxidation,out.oxygen_oxidation],expected['oxidation'],rtol=2e-13,atol=1e-22)
    np.testing.assert_allclose([out.methane_stress,out.oxygen_stress],expected['stress'],rtol=2e-13,atol=1e-22)
    assert jnp.all(jnp.abs(out.resize_residual)<1e-15)
    # Reconstruct source receipts independently, including bubble transfer.
    np.testing.assert_allclose(out.source[0]*out.state.thickness+out.methane_oxidation*out.state.thickness,case['bubbles'],atol=1e-16)
    np.testing.assert_allclose(out.source[1]+out.oxygen_oxidation,0.,atol=1e-16)


def test_oxidation_uses_old_layer_before_resize_and_water_is_field_capacity_bounded():
    case=REFERENCE['cases'][1];state,soil,p=inputs(case)
    out=surface_gas_sources(state,soil,p,case['bubbles'],case['timestep'])
    old_potential=surface_oxidation(state.methane+case['bubbles']/state.thickness*case['timestep'],state.oxygen,soil,p)
    np.testing.assert_allclose(out.potential.methane,old_potential.methane,rtol=1e-14)
    wrong=surface_oxidation(out.state.methane+case['bubbles']/out.state.thickness*case['timestep'],out.state.oxygen,soil,p)
    assert abs(out.potential.methane-wrong.methane)>1e-9
    np.testing.assert_allclose(out.potential.water_volume,soil.porosity*(soil.saturated_suction/3400.)**(1./soil.exponent),rtol=1e-14)


def test_source_rejects_unrecalculated_leftover_in_both_limited_virtual_layer():
    case=next(c for c in REFERENCE['cases'] if c['name']=='both_limited_source_rejects_leftover');state,soil,p=inputs(case)
    out=surface_gas_sources(state,soil,p,case['bubbles'],case['timestep'])
    assert out.methane_stress<1. and out.oxygen_stress<1.
    assert not out.valid
    # This is a native source error branch, not an invented successful solve.
    assert out.source[1]+out.state.oxygen/case['timestep']>1e-12


def test_surface_temperature_and_geometry_gradients_and_batching():
    case=REFERENCE['cases'][1];state,soil,p=inputs(case)
    def response(x):
        s=soil._replace(temperature=soil.temperature+x[0],microtopography_sigma=soil.microtopography_sigma*x[1])
        return surface_gas_sources(state,s,p,case['bubbles'],case['timestep'])
    f=lambda x:response(x).methane_oxidation*response(x).state.thickness
    point=jnp.array([0.,1.]);eps=1e-4;gradient=jax.jit(jax.grad(f))(point)
    fd=jnp.array([(f(point.at[k].add(eps))-f(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-8,atol=1e-13)
    assert jnp.all(jax.vmap(response)(jnp.array([[0.,1.],[1.,1.1]])).valid)


@pytest.mark.parametrize('field,value',[('thickness',0.),('methane',-1.),('oxygen',jnp.nan)])
def test_invalid_surface_state_cannot_certify_sources(field,value):
    state,soil,p=inputs(REFERENCE['cases'][0])
    assert not surface_gas_sources(state._replace(**{field:jnp.array(value)}),soil,p,0.,1800.).valid
