"""Native selected mortality fusion/copy, new sentinels and differentiation."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.mortality_memory import (CohortMortalityMemory,new_mortality_memory,
    mortality_memory_valid,fuse_mortality_memory,copy_treefall_mortality,memory_from_natural_rates)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/mortality_memory_reference.json').read_text())


def inputs():return tuple(CohortMortalityMemory(*(jnp.array(x) for x in REFERENCE[key])) for key in ('recipient','donor'))


@pytest.mark.parametrize('case',REFERENCE['fusions'])
def test_original_native_mature_and_new_mortality_fusion_fields(case):
    a,b=inputs()
    out=jax.jit(fuse_mortality_memory)(a,b,case['recipient_number'],case['donor_number'],isnew=case['isnew'])
    assert out.valid
    np.testing.assert_allclose(jnp.array(out.state),case['expected'],rtol=2e-15)
    assert out.state.damage==a.damage  # deliberately not a weighted mean


@pytest.mark.parametrize('case',REFERENCE['copies'])
def test_original_native_copy_then_top_canopy_nan_diagnostic_writes(case):
    a,_=inputs()
    out=jax.jit(copy_treefall_mortality)(a,1 if case['top'] else 2)
    assert out.valid
    np.testing.assert_allclose(jnp.array(out.state),np.array(case['expected'],dtype=float),rtol=2e-15,equal_nan=True)


def test_new_diagnostics_keep_unknowns_and_zero_total_through_fusion_and_ad():
    a=new_mortality_memory();b=new_mortality_memory()
    assert mortality_memory_valid(a,isnew=True) and not mortality_memory_valid(a,isnew=False)
    out=fuse_mortality_memory(a,b,1.,2.,isnew=True)
    assert out.valid and out.state.total==0.
    assert all(jnp.isnan(v) for v in out.state[1:8])
    derivative=jax.jit(jax.grad(lambda n:fuse_mortality_memory(a,b,n,2.,isnew=True).state.total))(1.)
    assert derivative==0. and jnp.isfinite(derivative)


def test_native_weighted_total_derivative_is_independent_of_retained_damage_diagnostic():
    a,b=inputs()
    value=lambda x:fuse_mortality_memory(a._replace(total=x),b,2.,3.).state.total
    np.testing.assert_allclose(jax.jit(jax.grad(value))(a.total),.4,rtol=1e-15)
    assert jax.jit(jax.grad(lambda x:fuse_mortality_memory(a._replace(damage=x),b,2.,3.).state.total))(a.damage)==0.


def test_bad_counts_or_nonfinite_mature_rates_restore_complete_recipient():
    a,b=inputs()
    for donor,n in ((b,-1.),(b._replace(total=jnp.array(jnp.nan)),2.)):
        out=fuse_mortality_memory(a,donor,n,3.)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,a)
    with pytest.raises(ValueError,match='diagnostic axes'):
        mortality_memory_valid(a._replace(background=jnp.ones((2,1))))


def test_selected_total_uses_native_component_addition_order():
    from gpu_ctsm.biogeochem.mortality import MortalityRates
    rates=MortalityRates(jnp.array(1e16),jnp.array(1.),jnp.array(1.),jnp.array(0.),jnp.array(0.),jnp.array(0.),jnp.array(True))
    assert rates.total==jnp.array(1e16+2.)
    assert rates.total!=((rates.background+rates.starvation)+rates.hydraulic)
