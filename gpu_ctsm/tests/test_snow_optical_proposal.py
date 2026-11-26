import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.io.snicar import read_snow_optics,read_snow_aging
from gpu_ctsm.radiation.snow_radiation import radiation_tables
from gpu_ctsm.biogeophys.snow_grain import GrainFits,GrainParameters
from gpu_ctsm.driver.snow_optics import prepare_snow_optics
from test_snow_thermal_transfer import initial,apply,CASES,ROOT
from test_water_cycle import GRID


@pytest.fixture(scope='module')
def tables():
    directory=ROOT/'data/model_reference/snicardata'
    optics=directory/'snicar_optics_5bnd_c013122.nc';aging=directory/'snicar_drdt_bst_fit_60_c070416.nc'
    if not optics.exists() or not aging.exists():pytest.skip('fetch pinned SNICAR assets')
    rad=radiation_tables(read_snow_optics(optics,solar_spectrum='mid_latitude_winter',dust_optics='sahara'))
    data=read_snow_aging(aging)
    fits=GrainFits(*map(jnp.asarray,(data.tau,data.kappa,data.drdt0)))
    params=GrainParameters(**json.loads((ROOT/'fixtures/snow_grain_reference.json').read_text())['parameters'])
    return rad,fits,params


def prepare(state,land,tables,refreeze=None):
    rad,fits,params=tables
    topology,thermal=apply(state,land)
    fraction=jnp.where(jnp.sum(thermal.state.snow.water)>0,.5,0.)
    proposal=prepare_snow_optics(thermal,topology,GRID,17,fraction,.8*fraction,.7,0.,
        jnp.zeros_like(state.liquid) if refreeze is None else refreeze,260.,1800.,fits,params,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    return topology,thermal,proposal


@pytest.mark.parametrize('index',[0,3,4])
def test_ordered_thermal_grain_and_optical_state(index,tables):
    state,land=initial(CASES[index])
    topology,thermal,out=jax.jit(lambda s,l:prepare(s,l,tables))(state,land)
    assert out.valid
    assert out.ground.valid&out.radiation.valid&out.grain.valid
    np.testing.assert_allclose(jnp.sum(out.memory.aerosol,axis=0)+topology.removal.aerosol_removed,
                               jnp.sum(state.aerosol,axis=0),atol=1e-20)
    if thermal.unresolved_snow:
        assert out.memory.unresolved_radius==tables[2].minimum
        assert jnp.all(out.memory.aerosol==0)
        assert out.radiation.unresolved
    if jnp.any(topology.state.active):
        assert jnp.all(jnp.where(topology.state.active,out.memory.radius>=tables[2].minimum,True))


def test_aerosol_to_next_ground_optics_gradient_and_refreezing_input(tables):
    state,land=initial(CASES[0])
    response=lambda scale:jnp.sum(prepare(state._replace(aerosol=state.aerosol*scale),land,tables)[2].ground.direct)
    grad=jax.jit(jax.grad(response))(1.)
    f=jax.jit(response);eps=1e-4
    fd=(f(1.+eps)-f(1.-eps))/(2*eps)
    assert jnp.isfinite(grad)&(grad<0)
    np.testing.assert_allclose(grad,fd,rtol=2e-5,atol=1e-9)
    refrozen=prepare(state,land,tables,jnp.array([.001,0.,0.,0.,0.]))[2]
    old=prepare(state,land,tables)[2]
    assert refrozen.valid
    assert refrozen.memory.radius[0]>old.memory.radius[0]
