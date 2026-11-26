"""Native full FuseLitter coverage, stock/receipt journals and derivatives."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_litter import PatchLitter,fuse_patch_litter,patch_litter_valid
from gpu_ctsm.demography.seeds import DefaultSeedBank
from gpu_ctsm.state.litter import FragmentingLitter

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_litter_reference.json').read_text())


def inputs(key):
    flat=jnp.asarray(REFERENCE[key]);values=[];offset=0
    for _,shape in REFERENCE['fields']:
        size=int(np.prod(shape));values.append(flat[offset:offset+size].reshape(tuple(shape)));offset+=size
    return PatchLitter(FragmentingLitter(*values[:4]),FragmentingLitter(*values[4:8]),
        FragmentingLitter(*values[8:12]),DefaultSeedBank(*values[12:14]),values[14],values[15],
        DefaultSeedBank(*values[16:18]),values[18])


def flatten(s):return jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(s)])


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_complete_original_native_fuse_litter_matches_all_stocks_and_receipts(case):
    recipient,donor=inputs('recipient'),inputs('donor')
    out=jax.jit(fuse_patch_litter)(recipient,donor,*case['areas'])
    assert out.valid and patch_litter_valid(out.state)
    np.testing.assert_allclose(flatten(out.state),case['expected'],rtol=2e-15,atol=1e-16)
    # Signed incoming source receipts are kept through averaging.
    assert jnp.all(out.state.incoming.root<0.)
    assert abs(out.carbon_residual)<1e-4
    assert out.receipt_residual<1e-6


def test_stock_and_area_derivatives_match_independent_linear_journals():
    recipient,donor=inputs('recipient'),inputs('donor')
    def value(area):return jnp.vdot(flatten(fuse_patch_litter(recipient,donor,area,3.).state),jnp.arange(1.,85.))
    derivative=jax.jit(jax.grad(value))(2.)
    expected=jnp.vdot(flatten(recipient)-flatten(donor),jnp.arange(1.,85.))*3./25.
    np.testing.assert_allclose(derivative,expected,rtol=1e-13)
    epsilon=1e-4
    np.testing.assert_allclose(derivative,(value(2.+epsilon)-value(2.-epsilon))/(2.*epsilon),rtol=1e-8)
    def stock(leaf):
        s=recipient._replace(pools=recipient.pools._replace(leaf=leaf))
        return jnp.sum(fuse_patch_litter(s,donor,2.,3.).state.pools.leaf)*5.
    np.testing.assert_allclose(jax.jit(jax.grad(stock))(recipient.pools.leaf),jnp.full(3,2.),rtol=1e-15)


def test_bad_patch_area_stock_or_receipt_rolls_back_all_recipient_fields():
    recipient,donor=inputs('recipient'),inputs('donor')
    bad_stock=donor._replace(seeds=donor.seeds._replace(germinated=donor.seeds.germinated.at[0].set(-1.)))
    bad_receipt=donor._replace(fragmented=donor.fragmented._replace(root=donor.fragmented.root.at[0,0].set(jnp.nan)))
    for other,area in ((donor,0.),(bad_stock,2.),(bad_receipt,2.)):
        out=fuse_patch_litter(recipient,other,area,3.)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,recipient)
    wrong=donor._replace(seed_local=donor.seed_local[:2])
    with pytest.raises(ValueError,match='seed/flux axes'):fuse_patch_litter(recipient,wrong,2.,3.)
