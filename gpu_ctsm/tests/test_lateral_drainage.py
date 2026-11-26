"""Original compiled source water routing and differentiation."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_water_cycle import GRID,HYDRAULICS
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.biogeophys.lateral_drainage import nonhillslope_lateral_drainage

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/lateral_drainage_reference.json').read_text())


def run(case,scalar=None,temperature=None):
    soil=SoilState(jnp.full(4,280.) if temperature is None else temperature,jnp.array(case['liquid']),jnp.array(case['ice']))
    eff=jnp.maximum(0.,HYDRAULICS.porosity-soil.ice/(917.*GRID.thickness))
    return nonhillslope_lateral_drainage(GRID,soil,HYDRAULICS,case['depth'],case['bedrock'],eff,
        case['slope'],case['scalar'] if scalar is None else scalar,2.,.02,6.,0.,.01,1800.)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_compiled_original_nonhillslope_soil_branch(case):
    out=jax.jit(run)(case['inputs'])
    actual=jnp.concatenate((out.soil.liquid,out.soil.ice,jnp.array([out.water_table_depth,
        out.drainage,out.surface_water,out.ice_runoff,out.requested])))
    expected=np.asarray(case['output'],dtype=float)
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-12)
    assert bool(out.valid)==bool(np.all(np.isfinite(expected)))
    assert abs(out.water_residual)<1e-9


def test_unfunded_minimum_water_is_explicit_signed_drainage_credit():
    out=run(REFERENCE['cases'][7]['inputs'])
    assert out.precision_import>0. and out.drainage<0.
    assert out.physical_drainage==0.
    np.testing.assert_allclose(out.precision_import,-out.drainage*1800.,atol=1e-14)
    np.testing.assert_allclose(out.soil.liquid,.01,atol=1e-14)


def test_scalar_gradient_and_vmap_include_source_bedrock_limit():
    case=REFERENCE['cases'][0]['inputs']
    f=lambda scalar:jnp.sum(run(case,scalar).soil.liquid*jnp.arange(1.,5.))
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.01),(f(.01+eps)-f(.01-eps))/(2*eps),rtol=2e-7,atol=1e-7)
    batch=jax.jit(jax.vmap(lambda scalar:run(case,scalar)))(jnp.array([0.,.01,1000.]))
    assert jnp.all(batch.valid)
    assert batch.physical_drainage[-1]<batch.requested[-1]


def test_invalid_parameters_do_not_become_valid_by_stock_clipping():
    case=REFERENCE['cases'][0]['inputs']
    assert not run({**case,'bedrock':0}).valid
    assert not run({**case,'scalar':-1.}).valid
    assert not run({**case,'liquid':[-1.,55.,110.,200.]}).valid


def test_held_temperature_redistribution_has_explicit_energy_receipt():
    from gpu_ctsm.biogeophys.phase_change import enthalpy
    case=REFERENCE['cases'][9]['inputs'];temperature=jnp.array([280.,285.,290.,295.])
    out=jax.jit(run)(case,temperature=temperature)
    assert out.valid and out.source_energy_change!=0.
    np.testing.assert_array_equal(out.soil.temperature,temperature)
    before=jnp.sum(enthalpy(temperature,jnp.array(case['liquid']),jnp.array(case['ice']),1e5))
    after=jnp.sum(enthalpy(*out.soil,1e5))
    exported=1800.*(out.drainage_enthalpy_flux+out.ice_enthalpy_flux)+out.surface_enthalpy
    np.testing.assert_allclose(after-before+exported,
        out.source_energy_change+out.precision_enthalpy,atol=1e-7)
