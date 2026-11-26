"""Compact record scans keep failed proposals out of journals and AD."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.trajectory import integrate_records


class Step(NamedTuple):
    checkpoint: object
    flux: object
    committed: object


def run(parameter,records,rematerialize=True):
    def advance(state,record):
        value=state+parameter*record
        return Step(value,value**2,record>=0.)
    return integrate_records(jnp.array(0.),records,advance,lambda p:p.flux,jnp.array(0.),
        rematerialize=rematerialize)


def test_compact_scan_and_chunked_parameter_gradients_keep_initial_dependency():
    records=jnp.arange(1.,7.)
    out=jax.jit(run)(2.,records)
    assert out.valid and out.first_failure==-1 and jnp.all(out.accepted)
    np.testing.assert_array_equal(out.receipts,(2.*jnp.cumsum(records))**2)
    def chunked(p):
        first=run(p,records[:3])
        return integrate_records(first.checkpoint,records[3:],
            lambda s,r:Step(s+p*r,(s+p*r)**2,True),lambda p:p.flux,jnp.array(0.)).checkpoint
    np.testing.assert_allclose(jax.jit(jax.grad(chunked))(2.),jnp.sum(records))
    for remat in (True,False):
        derivative=jax.jit(jax.grad(lambda p:jnp.sum(run(p,records,remat).receipts)))(2.)
        np.testing.assert_allclose(derivative,4.*jnp.sum(jnp.cumsum(records)**2))


def test_failure_stops_trajectory_and_restores_checkpoint_and_journals():
    records=jnp.array([1.,2.,-1.,100.])
    out=jax.jit(run)(2.,records)
    assert not out.valid and out.first_failure==2
    np.testing.assert_array_equal(out.accepted,[True,True,False,False])
    np.testing.assert_array_equal(out.receipts,[4.,36.,0.,0.])
    assert out.checkpoint==6.
    np.testing.assert_allclose(jax.jit(jax.grad(lambda p:run(p,records).checkpoint))(2.),3.)


def test_empty_scan_and_mismatched_record_axes():
    out=run(2.,jnp.empty(0))
    assert out.valid and out.first_failure==-1 and out.checkpoint==0.
    assert out.accepted.shape==(0,)
    with pytest.raises(ValueError,match='time axes'):
        integrate_records(0.,(jnp.zeros(2),jnp.zeros(3)),None,None,0.)
