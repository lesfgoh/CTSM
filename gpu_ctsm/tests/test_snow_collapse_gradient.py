import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from test_unresolved_exchange import thin_state,step


def test_collapse_then_shared_phase_trajectory_gradient():
    old=thin_state()._replace(unresolved_snow=False)
    def response(heat):
        first=step(old,heat=heat)
        second=step(first.state,heat=heat)
        return second.state.land.soil.temperature[0]
    eps=1e-3
    derivative=jax.jit(jax.grad(response))(0.)
    numerical=(response(eps)-response(-eps))/(2.*eps)
    np.testing.assert_allclose(derivative,numerical,rtol=3e-4,atol=1e-7)
