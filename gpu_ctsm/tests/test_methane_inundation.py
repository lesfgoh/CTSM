"""Native inundation transitions and explicit first-step/O2 inventory changes."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_inundation import (MethaneInundationMemory,advance_methane_inundation,mix_methane_inundation,zone_inventory)
from gpu_ctsm.biogeochem.methane_surface import SurfaceGasState
from gpu_ctsm.driver.methane_zone import MethaneZoneState
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_inundation_reference.json').read_text())


def run(c,new_fraction=None):
    memory=MethaneInundationMemory(*(jnp.array(c[k]) for k in MethaneInundationMemory._fields))
    update=advance_methane_inundation(memory,c['diagnosed_fraction'] if new_fraction is None else new_fraction,c['snow_depth'],
        c['runoff'],c['latitude'],c['timestep'],c['runoff_timescale'],c['high_latitude_factor'],c['redox_timescale'])
    def zone(key,surface,thickness,oxygen):
        return MethaneZoneState(jnp.array(c[key]),jnp.full(3,oxygen),SurfaceGasState(jnp.array(c[surface]),jnp.array(oxygen),jnp.array(c[thickness])),jnp.ones(3))
    dry=zone('unsaturated','dry_surface','dry_thickness',.1);wet=zone('saturated','wet_surface','wet_thickness',.8)
    mixed=mix_methane_inundation(dry,wet,memory.fraction,update.memory.fraction,memory.first_step,jnp.array([.1,.2,.3]))
    return update,mixed,dry,wet


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_native_memory_and_physical_virtual_ch4_mixing(case):
    update,mixed,old_dry,old_wet=jax.jit(lambda:run(case))();e=case['expected']
    assert update.valid and mixed.valid
    for k in ['fraction','pre_snow','lagged_fraction','lagged_runoff']:
        np.testing.assert_allclose(jnp.atleast_1d(getattr(update.memory,k)),e[k],rtol=2e-14,atol=1e-20)
    np.testing.assert_allclose(mixed.unsaturated.methane,e['unsaturated'],rtol=2e-14)
    np.testing.assert_allclose(mixed.saturated.methane,e['saturated'],rtol=2e-14)
    np.testing.assert_allclose(mixed.unsaturated.surface.methane,e['dry_surface'][0],rtol=2e-14)
    np.testing.assert_allclose(mixed.saturated.surface.methane,e['wet_surface'][0],rtol=2e-14)
    np.testing.assert_array_equal(mixed.unsaturated.oxygen,old_dry.oxygen)
    np.testing.assert_array_equal(mixed.saturated.oxygen,old_wet.oxygen)
    if not case['first_step']:assert abs(mixed.methane_change)<1e-12


def test_oxygen_area_change_and_first_step_mass_jump_are_explicit():
    _,mixed,_,_=run(REFERENCE['cases'][0])
    assert mixed.oxygen_change!=0.
    _,first,_,_=run(next(c for c in REFERENCE['cases'] if c['name']=='first_step_skips_mixing'))
    assert first.methane_change!=0.


def test_inundation_to_mixed_state_gradients_and_endpoints():
    c=REFERENCE['cases'][0]
    f=lambda fraction:jnp.sum(run(c,fraction)[1].saturated.methane)
    derivative=jax.jit(jax.grad(f))(.6);eps=1e-4
    np.testing.assert_allclose(derivative,(f(.6+eps)-f(.6-eps))/(2*eps),rtol=1e-7)
    assert jnp.all(jax.vmap(lambda fraction:run(c,fraction)[1].valid)(jnp.array([0.,.6,1.])))
    bad=dict(c,redox_timescale=-1.)
    assert not run(bad)[0].valid
