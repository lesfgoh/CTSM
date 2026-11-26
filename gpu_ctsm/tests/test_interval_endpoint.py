"""Deferred boundaries are selected, not integrated or taken from trials."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_evolving_interval import initial,storage,melt
from gpu_ctsm.state.hydrology import SurfaceWater
from gpu_ctsm.driver.evolving_interval import evolving_interval_step


class Boundary(NamedTuple):
    elapsed: jax.Array
    sample: jax.Array


def run(parameter=2.,attempts=16):
    state=initial();state=state._replace(land=state.land._replace(surface=SurfaceWater(.1,0.)))
    physics=melt(heat=10.,maximum=450.)
    def advance(old,time,dt):
        proposal=physics(old,time,dt)
        sample=jax.lax.cond(dt>450.,lambda _:jnp.sqrt(-parameter),
            lambda _:parameter*(time+dt),None)
        return proposal._replace(endpoint=Boundary(time+dt,sample))
    return evolving_interval_step(advance,state,1800.,storage,max_attempts=attempts,
        endpoint_template=Boundary(jnp.array(0.),jnp.array(0.)))


def test_only_last_accepted_boundary_is_retained_and_differentiated():
    out=jax.jit(run)()
    assert out.valid and out.accepted_steps==4
    assert jnp.sum(out.trace.used&~out.trace.accepted)>=2
    assert out.endpoint.elapsed==1800. and out.endpoint.sample==3600.
    # Includes rejected diagnostic NaNs; their paths cannot enter reverse AD.
    derivative=jax.jit(jax.grad(lambda p:run(p).endpoint.sample))(2.)
    np.testing.assert_allclose(derivative,1800.,rtol=1e-14)


def test_exhausted_interval_exposes_only_uncommittable_prefix():
    out=run(attempts=3)
    assert not out.valid and out.exhausted
    assert out.elapsed==450. and out.endpoint.elapsed==450.


def test_endpoint_requires_explicit_matching_template():
    state=initial()
    def callback(old,time,dt):return melt(heat=10.)(old,time,dt)._replace(endpoint=jnp.ones(2))
    with pytest.raises(ValueError,match='endpoint_template'):
        evolving_interval_step(callback,state,1800.,storage,max_attempts=1)
    with pytest.raises(ValueError,match='shapes and dtypes'):
        evolving_interval_step(callback,state,1800.,storage,max_attempts=1,endpoint_template=jnp.ones(3))
