"""Native phase/storage/diffusivity and snow/legacy-pond resistance checks."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_diffusion import (GasSoil,GasSnow,GasDiffusionParameters,
    gas_phase_partition,soil_gas_diffusivity,gas_surface_conductance)
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_diffusion_reference.json').read_text())


def inputs(c):
    soil=GasSoil(*(jnp.array(c[k]) for k in GasSoil._fields))
    p=GasDiffusionParameters(*(jnp.array(c[k]) for k in GasDiffusionParameters._fields))
    snow=GasSnow(*(jnp.array(c[k]) for k in ['snow_temperature','snow_thickness','snow_liquid','snow_ice']),
        jnp.arange(2)>=2-c['snow_layers'])
    return soil,p,snow


def run(c):
    soil,p,snow=inputs(c)
    phase=gas_phase_partition(jnp.array(c['concentration']),jnp.array(c['surface_concentration']),jnp.array(c['atmosphere']),
        soil,c['water_table_layer'],saturated=c['saturated'],freeze_out=c['freeze_out'])
    diffusion=soil_gas_diffusivity(soil,phase,p,c['water_table_layer'],saturated=c['saturated'])
    conductance=gas_surface_conductance(soil,snow,p,c['ground_conductance'])
    return phase,diffusion,conductance


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_complete_native_phase_soil_and_snow_resistance_blocks(case):
    phase,diffusion,surface=jax.jit(lambda:run(case))();e=case['expected']
    assert phase.valid and diffusion.valid and surface.valid
    for field in ['henry','capacity','bounded_water','liquid_fraction']:
        np.testing.assert_allclose(getattr(phase,field),e[field],rtol=2e-13,atol=1e-24)
    np.testing.assert_allclose(phase.relative,jnp.stack((jnp.array(e['relative_methane']),jnp.array(e['relative_oxygen'])),axis=-1),rtol=2e-13,atol=1e-24)
    np.testing.assert_allclose(diffusion.value,e['diffusivity'],rtol=2e-13,atol=1e-24)
    for field,key in [('value','conductance'),('snow_resistance','snow_resistance'),('pond_resistance','pond_resistance'),('ground','ground')]:
        np.testing.assert_allclose(jnp.atleast_1d(getattr(surface,field)),e[key],rtol=2e-13,atol=1e-24)
    # Capacities exactly recover original total-volume stocks, no new inventory.
    old=jnp.concatenate((jnp.array(case['surface_concentration'])[None,:],jnp.array(case['concentration'])),axis=0)
    np.testing.assert_allclose(phase.relative[1:]*phase.capacity,old,rtol=2e-14,atol=1e-24)


def test_storage_freezeout_and_cold_diffusion_are_distinct_source_controls():
    a=run(next(c for c in REFERENCE['cases'] if c['name']=='cold_no_storage_freezeout'))
    b=run(next(c for c in REFERENCE['cases'] if c['name']=='cold_storage_freezeout'))
    assert jnp.any(a[0].capacity!=b[0].capacity)
    np.testing.assert_array_equal(a[1].value,b[1].value)
    pure=run(next(c for c in REFERENCE['cases'] if c['name']=='pure_ice_storage_floor'))
    np.testing.assert_array_equal(pure[0].liquid_fraction,.05)
    np.testing.assert_array_equal(pure[1].value[1:],1e-12)


def test_snow_resistance_and_legacy_pond_do_not_double_count():
    c=next(c for c in REFERENCE['cases'] if c['name']=='closed_air_pores')
    no_snow=run(c)[2];snow=run(dict(c,snow_layers=2))[2]
    assert jnp.all(no_snow.pond_resistance>0.)
    np.testing.assert_array_equal(snow.pond_resistance,0.)
    assert jnp.all(snow.snow_resistance>0.)
    soil,p,s=inputs(c)
    # Inactive capacity slots may carry sentinels; preserve source masking.
    inactive=s._replace(temperature=jnp.full(2,jnp.nan),thickness=jnp.full(2,jnp.nan),liquid=jnp.full(2,jnp.nan),ice=jnp.full(2,jnp.nan))
    out=gas_surface_conductance(soil,inactive,p,.01)
    assert out.valid
    np.testing.assert_array_equal(out.value,no_snow.value)
    assert not gas_surface_conductance(soil,s._replace(active=jnp.array([True,False])),p,.01).valid


def test_phase_diffusivity_and_snow_gradients_vs_finite_difference():
    c=REFERENCE['cases'][0];soil,p,snow=inputs(c)
    def response(x):
        f=soil._replace(temperature=soil.temperature+x[0],organic_matter=soil.organic_matter*x[1])
        phase=gas_phase_partition(jnp.array(c['concentration']),jnp.array(c['surface_concentration']),jnp.array(c['atmosphere']),f,2)
        d=soil_gas_diffusivity(f,phase,p,2)
        return jnp.sum(phase.relative[1:])+jnp.sum(d.value)*1e6
    point=jnp.array([0.,1.]);eps=1e-4;gradient=jax.jit(jax.grad(response))(point)
    fd=jnp.array([(response(point.at[k].add(eps))-response(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-7,atol=1e-8)
    def snow_response(scale):return jnp.sum(gas_surface_conductance(soil,snow._replace(active=jnp.array([True,True]),ice=snow.ice*scale),p,.01).value)
    np.testing.assert_allclose(jax.grad(snow_response)(1.),(snow_response(1+eps)-snow_response(1-eps))/(2*eps),rtol=1e-7,atol=1e-13)
    assert jnp.all(jnp.isfinite(jax.grad(lambda water:jnp.sum(run(dict(c,water_volume=water,water_table_layer=3))[1].value))(jnp.full(3,.6))))
    batch=jax.vmap(lambda x:run(dict(c,ground_conductance=x)))(jnp.array([.01,.02]))
    assert jnp.all(batch[0].valid) and jnp.all(batch[1].valid) and jnp.all(batch[2].valid)


@pytest.mark.parametrize('overrides',[dict(porosity=[0.,.5,.5]),dict(water_table_layer=4),dict(exponent=[0.,4.,4.]),
    dict(liquid=[-1.,10.,10.]),dict(saturated=True,water_table_layer=1)])
def test_invalid_soil_phase_cannot_certify_diffusivity(overrides):
    phase,diffusion,_=run(dict(REFERENCE['cases'][0],**overrides))
    assert not phase.valid and not diffusion.valid
