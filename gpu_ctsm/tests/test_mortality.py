import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.mortality import MortalityParameters,mortality_rates,mortality_root_temperature
from gpu_ctsm.demography.mortality import mortality_number_derivative

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/mortality_reference.json').read_text())


def evaluate(case,storage=None,active=True):
    temperature=mortality_root_temperature(jnp.array(case['root']),jnp.array(case['soil']))
    rates=mortality_rates(case['storage'] if storage is None else storage,case['target'],case['dbh'],case['age'],
        case['btran'],temperature,case['mean_temp'],case['habit'],case['status'],
        MortalityParameters(**case['parameters']),starvation_model=case['model'],active=active)
    return rates,temperature


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_mortality_rates_and_root_temperature_match_compiled_native_bodies(case):
    rates,temperature=jax.jit(lambda:evaluate(case))()
    assert rates.valid and temperature.valid
    np.testing.assert_allclose(jnp.array(rates[:6]),case['expected'][:6],rtol=2e-14,atol=1e-30)
    assert temperature.layer==case['expected'][6]-1
    assert temperature.minimum_temperature==case['expected'][7]
    derivative=mortality_number_derivative(rates,**case['population'])
    assert derivative.valid
    np.testing.assert_allclose(derivative.derivative,case['expected'][8],rtol=2e-14)
    np.testing.assert_allclose(case['population']['number']+derivative.derivative*case['population']['years_per_day'],
        case['expected'][9],rtol=2e-14)


def test_storage_starvation_gradients_match_independent_finite_differences_and_batches():
    for model in (1,2):
        case={**REFERENCE['cases'][0],'model':model}
        value=lambda storage:evaluate(case,storage)[0].total
        point=.2;epsilon=1e-5
        derivative=jax.jit(jax.grad(value))(point)
        np.testing.assert_allclose(derivative,(value(point+epsilon)-value(point-epsilon))/(2*epsilon),rtol=1e-9)
        assert derivative<0.
        batched=jax.jit(jax.vmap(lambda x:evaluate(case,x)[0]))(jnp.array([.1,.2,.6]))
        assert jnp.all(batched.valid)


def test_inactive_payloads_and_source_invalid_zero_threshold_branch():
    case=REFERENCE['cases'][0]
    rates,_=evaluate(case,jnp.nan,active=False)
    assert rates.valid and rates.total==0.
    invalid={**case,'btran':0.,'parameters':{**case['parameters'],'hydraulic_threshold':0.}}
    assert not evaluate(invalid)[0].valid
    assert not evaluate({**case,'dbh':0.})[0].valid
    with pytest.raises(ValueError,match='starvation model'):
        evaluate({**case,'model':3})


def test_source_root_prefix_exact_threshold_and_first_layer_fallback():
    t=jnp.array([298.,297.,270.])
    at=mortality_root_temperature(jnp.array([.5,.25,.25]),t)
    assert at.layer==1 and at.minimum_temperature==297.
    fallback=mortality_root_temperature(jnp.zeros(3),t)
    assert fallback.valid and fallback.layer==0 and fallback.minimum_temperature==298.
