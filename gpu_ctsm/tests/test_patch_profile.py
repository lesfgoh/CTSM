import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_profile import patch_size_profile,patch_fusion_decision

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_profile_reference.json').read_text())


@pytest.mark.parametrize('index',[0,1])
def test_complete_native_structural_profile_and_source_bin_edges(index):
    d=jnp.asarray(REFERENCE['diameter']);n=jnp.arange(1.,9.);carbon=.25*n;pft=jnp.arange(8,dtype=jnp.int32)%3
    area=REFERENCE['areas'][index]
    out=jax.jit(lambda d,n,c:patch_size_profile(d,n,c,pft,area,pft_capacity=3))(d,n,carbon)
    assert out.valid and out.unbinned_number==1.
    np.testing.assert_allclose(out.value,jnp.asarray(REFERENCE['profiles'][index]).reshape(3,6),rtol=2e-15)
    # Source 'AGB' profile uses only structure, not total live plant carbon.
    np.testing.assert_allclose(jnp.sum(out.value)*area,jnp.sum(carbon[1:]*n[1:]),rtol=1e-15)


@pytest.mark.parametrize('row',REFERENCE['decisions'])
def test_original_age_minimum_biomass_and_profile_difference_block(row):
    age1,age2,tol,expected=row[:4]
    a=jnp.asarray(row[4:22]).reshape(3,6);b=jnp.asarray(row[22:]).reshape(3,6)
    out=jax.jit(lambda a,b:patch_fusion_decision(a,age1,1,-999,b,age2,1,-999,tol))(a,b)
    assert out.valid and bool(out.fuse)==bool(expected)


def test_class_labels_and_identity_cannot_be_overridden_by_forced_fusion():
    a=jnp.zeros((3,6))
    call=lambda land1,land2,label1,label2,**kw:patch_fusion_decision(a,300.,land1,label1,a,300.,land2,label2,.1,**kw)
    assert call(1,1,-999,-999).fuse
    assert not call(1,2,0,0).fuse
    assert not call(0,0,0,0).fuse
    assert not call(1,1,0,0,distinct=False).fuse
    assert not call(1,1,0,1,nocomp=True).fuse
    assert call(1,1,1,1,nocomp=True).fuse


def test_profile_inventory_gradient_and_inactive_nan_payloads():
    d=jnp.asarray(REFERENCE['diameter']);n=jnp.arange(1.,9.);carbon=.25*n;pft=jnp.arange(8,dtype=jnp.int32)%3
    def value(c):return jnp.sum(patch_size_profile(d,n,c,pft,2.,pft_capacity=3).value)
    derivative=jax.jit(jax.grad(value))(carbon)
    np.testing.assert_allclose(derivative,jnp.where(d<=1e8,n/2.,0.),rtol=1e-15)
    m=jnp.arange(8)!=3
    out=patch_size_profile(jnp.where(m,d,jnp.nan),jnp.where(m,n,jnp.nan),jnp.where(m,carbon,jnp.nan),
        jnp.where(m,pft,-1),2.,pft_capacity=3,active=m)
    assert out.valid and jnp.all(jnp.isfinite(out.value))
    bad=patch_size_profile(d,n,carbon,pft,0.,pft_capacity=3)
    assert not bad.valid
