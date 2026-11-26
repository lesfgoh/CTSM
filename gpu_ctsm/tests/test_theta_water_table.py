import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_water_cycle import GRID,HYDRAULICS
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.biogeophys.groundwater import theta_water_table

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/theta_water_table_reference.json').read_text())


def run(saturation,bedrock):
    water=jnp.asarray(saturation)*1000.*GRID.thickness*HYDRAULICS.porosity
    return theta_water_table(GRID,SoilState(jnp.full(4,280.),water,jnp.zeros(4)),HYDRAULICS.porosity,bedrock)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_original_compiled_theta_table_and_default_real_threshold(case):
    out=jax.jit(run)(jnp.array(case['inputs']['saturation']),case['inputs']['bedrock'])
    assert out.valid
    np.testing.assert_allclose(out.depth,case['output'][0],rtol=2e-13,atol=1e-14)
    assert out.unsaturated_layer==int(case['output'][1])-1


def test_table_gradient_batch_and_invalid_bedrock():
    f=lambda s:run(jnp.array([.2,s,.95,1.]),4).depth
    eps=1e-6
    np.testing.assert_allclose(jax.grad(f)(.7),(f(.7+eps)-f(.7-eps))/(2*eps),rtol=1e-7)
    out=jax.jit(jax.vmap(lambda s:run(s,4)))(jnp.array([[.2,.7,.95,1.],[1.,1.,1.,1.]]))
    assert jnp.all(out.valid)
    assert not run(jnp.ones(4),0).valid
