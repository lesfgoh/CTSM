"""Complete original pseudo-age and pointer insertion, including unsorted old ages."""
import json
from pathlib import Path
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_spawning import _insert_order

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_insertion_reference.json').read_text())


class Fields(NamedTuple):
    active:object
    landuse:object
    nocomp_label:object
    age:object


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_native_insert_patch_endpoint_interior_ties_and_category_pseudoage(case):
    rows=jnp.array(case['old']);new=jnp.array(case['new'])
    old=Fields(jnp.array([True,True,True,False]),
        jnp.concatenate((rows[:,0].astype(jnp.int32),jnp.array([0],jnp.int32))),
        jnp.concatenate((rows[:,1].astype(jnp.int32),jnp.array([0],jnp.int32))),
        jnp.concatenate((rows[:,2],jnp.array([jnp.nan]))))
    patch=Fields(jnp.array(True),new[0].astype(jnp.int32),new[1].astype(jnp.int32),new[2])
    order,valid=jax.jit(_insert_order)(old,patch)
    assert valid
    # Array append uses capacity slot four; native fixture identifies new as 3.
    np.testing.assert_array_equal(jnp.where(order==4,3,order),case['expected'])


def test_full_patch_capacity_cannot_commit_a_truncated_insertion():
    old=Fields(jnp.ones(3,bool),jnp.ones(3,jnp.int32),jnp.ones(3,jnp.int32),jnp.array([1.,2.,3.]))
    new=Fields(jnp.array(True),jnp.array(1,jnp.int32),jnp.array(1,jnp.int32),jnp.array(0.))
    _,valid=_insert_order(old,new)
    assert not valid
