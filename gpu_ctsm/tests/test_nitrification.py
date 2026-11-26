import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.nitrification import (NitrogenGasSoil,MethaneOxygen,AnaerobicParameters,
    NitrogenGasParameters,nitrogen_gas_potentials,soil_anoxia)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/nitrification_reference.json').read_text())


def inputs(c):
    soil=NitrogenGasSoil(*(jnp.array(c['soil'][key]) for key in NitrogenGasSoil._fields))
    oxygen=MethaneOxygen(*(jnp.array(c['oxygen'][key]) for key in MethaneOxygen._fields))
    anaerobic=AnaerobicParameters(*(jnp.array(c['anoxia_parameters'][key]) for key in AnaerobicParameters._fields))
    parameters=NitrogenGasParameters(*(jnp.array(c['parameters'][key]) for key in NitrogenGasParameters._fields))
    return tuple(jnp.array(c[key]) for key in ('ammonium','nitrate','potential_respiration','temperature_scalar','moisture_scalar'))+(soil,parameters,anaerobic,oxygen)


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_complete_source_nitrification_denitrification_and_diagnostics(c):
    out=jax.jit(lambda *args:nitrogen_gas_potentials(*args,use_methane=c['use_methane'],no_frozen=c['no_frozen']))(*inputs(c))
    assert out.valid
    anoxia=dict(anaerobic_fraction=out.anoxia.fraction,**{key:getattr(out.anoxia,key) for key in
        ('relative_diffusivity','minimum_radius','radius','water_gas_diffusivity_ratio','organic_fraction')})
    for key,reference in c['expected'].items():
        if not c['use_methane'] and key in ('minimum_radius','radius','water_gas_diffusivity_ratio','organic_fraction'):
            continue  # undefined/unused Fortran scratch is not an oracle
        value=anoxia[key] if key in anoxia else getattr(out,key)
        np.testing.assert_allclose(value,reference,rtol=1e-12,atol=1e-15,err_msg=key)


def test_liquid_and_total_water_have_distinct_source_roles():
    args=inputs(REFERENCE['cases'][0]);soil=args[5]
    base=nitrogen_gas_potentials(*args)
    more_liquid=nitrogen_gas_potentials(*args[:5],soil._replace(liquid=soil.liquid*1.1),*args[6:])
    assert base.valid and more_liquid.valid
    np.testing.assert_array_equal(base.water_filled_percent,more_liquid.water_filled_percent)
    assert jnp.all(more_liquid.wet_bulk_density>base.wet_bulk_density)
    more_total=nitrogen_gas_potentials(*args[:5],soil._replace(total_water_volume=soil.total_water_volume*.8),*args[6:])
    assert more_total.valid
    np.testing.assert_array_equal(base.wet_bulk_density,more_total.wet_bulk_density)
    assert jnp.all(more_total.water_filled_percent<base.water_filled_percent)


def test_anoxia_and_respiration_to_denitrification_gradient_and_batching():
    args=inputs(REFERENCE['cases'][0])
    def response(scale):
        oxygen=args[8]._replace(consumption=args[8].consumption*scale)
        return nitrogen_gas_potentials(*args[:8],oxygen)
    f=lambda scale:jnp.sum(response(scale).denitrification)
    derivative=jax.jit(jax.grad(f))(1.);eps=1e-4
    np.testing.assert_allclose(derivative,(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-7,atol=1e-13)
    assert derivative>0.
    batch=jax.vmap(response)(jnp.array([.5,1.]))
    assert jnp.all(batch.valid) and batch.denitrification[0].sum()<batch.denitrification[1].sum()
    g=lambda hr:jnp.sum(nitrogen_gas_potentials(*args[:2],args[2]*hr,*args[3:]).denitrification)
    d=jax.jit(jax.grad(g))(1.)
    np.testing.assert_allclose(d,(g(1.+eps)-g(1.-eps))/(2*eps),rtol=1e-7,atol=1e-13)
    assert d>0.


def test_zero_substrate_and_inactive_oxygen_have_finite_conditional_gradients():
    args=inputs(REFERENCE['cases'][0]);oxygen=MethaneOxygen(jnp.zeros(3),jnp.full(3,jnp.nan))
    out=nitrogen_gas_potentials(*args[:8],oxygen)
    assert out.valid and jnp.all(out.anoxia.fraction==0.)
    def f(hr):
        return nitrogen_gas_potentials(args[0],jnp.zeros(3),jnp.full(3,hr),*args[3:]).denitrification.sum()
    assert jnp.isfinite(jax.jit(jax.grad(f))(0.))
    assert f(0.)==0.
    off=nitrogen_gas_potentials(*args[:5],args[5]._replace(field_capacity=jnp.full(3,jnp.nan)),
        args[6],None,None,use_methane=False)
    assert off.valid and jnp.all(off.anoxia.fraction==0.) and jnp.all(off.gas_diffusivity==0.)


def test_invalid_parameters_and_missing_methane_boundary_do_not_enable_rates():
    args=inputs(REFERENCE['cases'][0]);soil=args[5]
    assert not nitrogen_gas_potentials(*args[:5],soil._replace(thickness=-soil.thickness),*args[6:]).valid
    assert not nitrogen_gas_potentials(*args[:5],soil._replace(field_capacity=soil.porosity+.1),*args[6:]).valid
    assert not nitrogen_gas_potentials(*args[:6],args[6]._replace(respiration_coefficient=jnp.array(-1.)),*args[7:]).valid
    with pytest.raises(ValueError,match='oxygen'):
        nitrogen_gas_potentials(*args[:8],None)
