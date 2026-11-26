"""Original non-burning TransLitterNewPatch, all 84 represented fields."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_treefall import donate_unburned_litter
from test_patch_litter import inputs,flatten

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/litter_donation_reference.json').read_text())


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_original_native_complete_litter_donation(case):
    donor=inputs('donor');receiver=inputs('recipient')
    if case['empty']:receiver=jax.tree.map(jnp.zeros_like,receiver)
    out=jax.jit(donate_unburned_litter)(donor,receiver,case['area'],case['donation'],
        case['receiver_area'],localization=case['localization'])
    assert out.valid
    np.testing.assert_allclose(flatten(out.donor),case['donor'],rtol=3e-15,atol=1e-14)
    np.testing.assert_allclose(flatten(out.receiver),case['receiver'],rtol=3e-15,atol=1e-14)
    assert abs(out.stock_residual)<1e-9 and out.flux_residual<1e-9
    for field in ('incoming','seed_local','seed_external','germination'):
        jax.tree.map(np.testing.assert_array_equal,getattr(out.receiver,field),getattr(receiver,field))


def test_invalid_geometry_or_stock_restores_both_complete_states():
    donor=inputs('donor');receiver=inputs('recipient')
    bad=donor._replace(pools=donor.pools._replace(leaf=donor.pools.leaf.at[0].set(-1.)))
    for d,area in ((donor,0.),(donor,101.),(bad,20.)):
        out=donate_unburned_litter(d,receiver,100.,area,50.)
        # Zero donation is a valid no-op; an empty receiver area is invalid.
        if area==0.:out=donate_unburned_litter(d,receiver,100.,20.,0.)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.donor,d)
        jax.tree.map(np.testing.assert_array_equal,out.receiver,receiver)


def test_donation_derivatives_follow_absolute_stock_and_receipt_transfers():
    donor=inputs('donor');receiver=inputs('recipient')
    def value(area):
        out=donate_unburned_litter(donor,receiver,100.,area,50.,localization=.3)
        return jnp.vdot(flatten(out.receiver),jnp.arange(1.,85.))
    derivative=jax.jit(jax.grad(value))(20.)
    epsilon=1e-3
    np.testing.assert_allclose(derivative,(value(20.+epsilon)-value(20.-epsilon))/(2*epsilon),rtol=1e-8)
    assert jnp.isfinite(derivative) and derivative!=0.
