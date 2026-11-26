"""Complete source oxidation body, stoichiometry and conditional gradients."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_oxidation import MethaneOxidationParameters,methane_oxidation_potential
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_oxidation_reference.json').read_text())


def run(c,temperature_shift=0.,methane_scale=1.):
    p=MethaneOxidationParameters(*(c[field] for field in MethaneOxidationParameters._fields))
    return methane_oxidation_potential(jnp.array(c['methane'])*methane_scale,jnp.array(c['oxygen']),
        jnp.array(c['temperature'])+temperature_shift,jnp.array(c['water']),jnp.array(c['porosity']),
        jnp.array(c['potential']),c['jwt'],p,saturated=c['saturated'])


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_complete_compiled_source_oxidation_body(case):
    out=jax.jit(lambda:run(case))()
    assert out.valid
    for field in ['methane','oxygen']:
        np.testing.assert_allclose(getattr(out,field),case['expected'][field],rtol=2e-13,atol=1e-25)
    np.testing.assert_array_equal(out.oxygen,2.*out.methane)


def test_temperature_and_concentration_gradients_and_batching():
    c=REFERENCE['cases'][0]
    f=lambda x:jnp.sum(run(c,x[0],x[1]).methane)
    x=jnp.array([0.,1.]);gradient=jax.jit(jax.grad(f))(x);eps=1e-4
    fd=jnp.array([(f(x.at[k].add(eps))-f(x.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-7,atol=1e-15)
    assert jnp.all(gradient>0.)
    assert jnp.all(jax.vmap(lambda t:run(c,t))(jnp.array([0.,1.])).valid)
    frozen=dict(c,temperature=[270.,270.,270.])
    np.testing.assert_array_equal(jax.grad(lambda t:jnp.sum(run(frozen,t).methane))(0.),0.)
    # Zero reactant remains differentiable (conditional one-sided physical slope).
    assert jnp.isfinite(jax.grad(lambda s:jnp.sum(run(c,0.,s).methane))(0.))


def test_water_table_decisions_and_potential_units_are_explicit():
    c=REFERENCE['cases'][0];a=run(c);b=run(dict(c,saturated=True))
    # sat selects kinetics; jwt separately selects Henry partitioning.
    np.testing.assert_array_equal(a.dissolved_methane,b.dissolved_methane)
    assert jnp.any(a.methane!=b.methane)
    bad_units=run(dict(c,potential=[v*9.8e-6 for v in c['potential']]))
    assert jnp.any(a.moisture_factor!=bad_units.moisture_factor)


@pytest.mark.parametrize('overrides',[dict(jwt=-1),dict(jwt=4),dict(jwt=1.5),dict(oxygen=[-1.,0.,0.]),
    dict(porosity=[0.,.5,.5]),dict(critical_potential=0.),dict(q10=0.)])
def test_invalid_source_inputs_cannot_certify_potentials(overrides):
    assert not run(dict(REFERENCE['cases'][0],**overrides)).valid
