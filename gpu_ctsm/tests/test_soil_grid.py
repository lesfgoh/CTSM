import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.soil_grid import (
    exponential_soil_grid,grid_from_interfaces,map_layer_properties,surface_input_interfaces)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/soil_reference.json').read_text())


def test_compiled_source_grid_and_input_bottom_convention():
    grid=jax.jit(exponential_soil_grid)()
    assert grid.valid
    for name,value in REFERENCE['grid'].items():
        np.testing.assert_allclose(getattr(grid,name),value,rtol=1e-13,atol=1e-15)
    edges=surface_input_interfaces(10)
    np.testing.assert_allclose(edges,grid.interfaces[:11],rtol=1e-14)
    assert edges[-1]!=exponential_soil_grid(10).interfaces[-1]
    node=map_layer_properties(jnp.arange(1.,11.),edges,grid,method='node',deep_policy='repeat_last')
    assert node.valid
    np.testing.assert_allclose(node.values,jnp.concatenate((jnp.arange(1.,11.),jnp.full(5,10.))))
    assert not map_layer_properties(jnp.ones(10),edges,grid,method='node',deep_policy='error').valid


def test_overlap_integrals_and_mapping_gradient():
    edges=jnp.array([0.,.1,.4,1.]);target=grid_from_interfaces([0.,.2,.6,1.])
    values=jnp.array([2.,3.,5.])
    out=jax.jit(lambda v:map_layer_properties(v,edges,target,method='overlap',deep_policy='error'))(values)
    assert out.valid
    np.testing.assert_allclose(jnp.sum(out.values*target.thickness),jnp.sum(values*jnp.diff(edges)),rtol=1e-14)
    grad=jax.grad(lambda v:jnp.sum(map_layer_properties(v,edges,target,method='overlap',deep_policy='error').values*target.thickness))(values)
    np.testing.assert_allclose(grad,jnp.diff(edges),atol=1e-15)
    batch=map_layer_properties(jnp.stack((values,2*values)),edges,target,method='overlap',deep_policy='error')
    np.testing.assert_allclose(batch.values[1],2*batch.values[0])
    assert np.all(batch.valid)


def test_invalid_grids_and_explicit_deep_policy():
    assert not grid_from_interfaces([0.,.2,.1]).valid
    with pytest.raises(ValueError,match='two'):
        exponential_soil_grid(1)
    with pytest.raises(ValueError,match='deep_policy'):
        map_layer_properties(jnp.ones(2),jnp.array([0.,.1,.2]),grid_from_interfaces([0.,.3]),method='node',deep_policy='guess')
    target=grid_from_interfaces([0.,.1,.3])
    out=map_layer_properties(jnp.array([5.]),jnp.array([0.,.1]),target,method='overlap',deep_policy='repeat_last')
    assert out.valid
    np.testing.assert_allclose(out.values,5.)
    np.testing.assert_allclose(out.coverage,[1.,0.])


def test_history_grid_and_surface_mapping_when_local_data_present():
    netcdf=pytest.importorskip('netCDF4')
    root=Path(__file__).parents[1]/'data/reference'
    if not (root/'Cheng_etal_ELMFATES_1000ensm_clm2h0.nc').exists():pytest.skip('local-only data absent')
    from gpu_ctsm.io import load_site_static
    from gpu_ctsm.io.soil import map_site_soil
    grid=exponential_soil_grid()
    with netcdf.Dataset(root/'Cheng_etal_ELMFATES_1000ensm_clm2h0.nc') as ds:
        np.testing.assert_allclose(grid.centers,ds['levgrnd'][:],rtol=1e-7,atol=1e-7)
    site=load_site_static(root/'SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc',root/'domain_1x1_Panama_ELM_c200422.nc')
    mapped=map_site_soil(site,grid,depth_convention='legacy_exponential_surface',ksat_units='mm/s',method='node',deep_policy='repeat_last')
    assert mapped.valid
    np.testing.assert_allclose(mapped.hydraulics.saturated_conductivity[:10],site.soil['KSAT'])
    assert mapped.metadata['initial_state'] is False
