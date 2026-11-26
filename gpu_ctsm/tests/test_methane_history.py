"""Native annual accumulator rollover and explicit first-year representation."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_history import MethaneAnnualHistory,methane_annual_update
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_history_reference.json').read_text())


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_native_annual_sequences(case):
    values=[case[k] for k in MethaneAnnualHistory._fields[:-1]]
    known=values[-1]!=1e36
    values=[0. if v==1e36 else v for v in values]
    initial=MethaneAnnualHistory(*(jnp.array(v) for v in values),jnp.array(known))
    def step(history,forcing):
        dt,hr,frac=forcing;out=methane_annual_update(history,hr,frac,dt,case['days_per_year'])
        return out.history,(jnp.stack(out.history[:-1]),out.history.initialized,out.valid)
    _,(values,initialized,valid)=jax.jit(lambda:jax.lax.scan(step,initial,tuple(jnp.array(case[k]) for k in ['timesteps','respirations','fractions'])))()
    expected=np.array(case['expected']);expected[expected==1e36]=0.
    np.testing.assert_allclose(values,expected,rtol=2e-14,atol=1e-20)
    assert jnp.all(valid)
    np.testing.assert_array_equal(initialized,np.array(case['expected'])[:,-1]!=1e36)


def test_first_year_known_flag_and_conditional_annual_gradient():
    from test_methane_production import inputs,REFERENCE as PROD
    from gpu_ctsm.biogeochem.methane_production import methane_production
    f,p,flags=inputs(PROD['cases'][2])
    f=f._replace(annual_inundation=jnp.array(0.))
    unknown=methane_production(f,p,0,annual_inundation_known=False,**flags)
    missing=methane_production(f._replace(annual_inundation=None),p,0,**flags)
    np.testing.assert_array_equal(unknown.methane,missing.methane)
    assert jnp.any(unknown.methane>methane_production(f,p,0,annual_inundation_known=True,**flags).methane)
    h=MethaneAnnualHistory(jnp.array(0.),jnp.array(0.),jnp.array(0.),jnp.array(0.),jnp.array(0.),jnp.array(False))
    objective=lambda hr:methane_annual_update(h,hr,.4,1800.,365.).history.temporary_inundation
    np.testing.assert_allclose(jax.grad(objective)(.001),1800./(365.*86400.)*.4,rtol=1e-14)
    assert not methane_annual_update(h,.001,.4,0.,365.).valid
