"""Processed rootr is consumed once; lagged conductance is accepted-step state."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.root_profiles import RootDistribution,PFTRootBoundary
from gpu_ctsm.driver.soil_column import soil_column_step,SoilBoundary
from gpu_ctsm.driver.fractional_land import fractional_land_step
from gpu_ctsm.driver.evolving_interval import IntervalProposal,evolving_interval_step
from test_evolving_interval import initial,storage
from test_fractional_land import STATE,SURFACES
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,Physiology,Patch

DISTRIBUTION=RootDistribution(jnp.asarray(.6),jnp.array([.1,.2,.3,.4]),jnp.asarray(True))


def test_processed_root_distribution_reaches_richards_without_reweighting():
    state=STATE.soil._replace(temperature=jnp.array([290.,295.,298.,300.]),
        liquid=STATE.soil.liquid*jnp.array([.6,.9,1.,1.]))
    boundary=SoilBoundary(0.,0.,.00002,0.,0.,298.,298.)
    out=jax.jit(lambda:soil_column_step(GRID,state,HYDRAULICS,THERMAL,boundary,
        None,None,None,900.,root_distribution=DISTRIBUTION))()
    assert out.valid
    np.testing.assert_allclose(out.roots.fractions,DISTRIBUTION.fractions,atol=0.)
    np.testing.assert_allclose(out.roots.sink,DISTRIBUTION.fractions*.00002,atol=1e-18)
    assert abs(out.energy_residual)<1e-5 and abs(out.water.water_residual)<1e-8


def test_pft_stress_callback_and_processed_distribution_share_water_heat():
    root_boundary=PFTRootBoundary(DISTRIBUTION,jnp.array([.2,1.]),jnp.array([.2,1.]),jnp.array([.5,.5]),True)
    def physiology(t,q,rb,stress):
        assert stress.shape==(2,)
        return Physiology(Patch(200./jnp.maximum(stress[0],.01)),jnp.isfinite(t)&jnp.isfinite(q)&jnp.isfinite(rb))
    out=jax.jit(lambda:fractional_land_step(GRID,STATE,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,None,None,None,1800.,INTERCEPTION,AQUIFER,SURFACES,
        phase_change_model=None,root_boundary=lambda soil:root_boundary))()
    assert out.valid
    np.testing.assert_allclose(out.water.soil.roots.fractions,DISTRIBUTION.fractions,atol=0.)
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8


def test_auxiliary_memory_only_updates_on_accepted_substeps_and_differentiates():
    state=initial()._replace(auxiliary=jnp.zeros(2))
    def response(gain):
        def advance(s,time,dt):
            new=s._replace(auxiliary=s.auxiliary+gain*jnp.array([1.,2.]))
            return IntervalProposal(new,0.,0.,0.,0.,dt<=450.)
        return evolving_interval_step(advance,state,1800.,storage,minimum_timestep=1.,max_attempts=16)
    out=jax.jit(response)(1.)
    assert out.valid and out.accepted_steps==4 and jnp.any(out.trace.used&~out.trace.accepted)
    np.testing.assert_array_equal(out.state.auxiliary,[4.,8.])
    np.testing.assert_allclose(jax.jit(jax.grad(lambda gain:response(gain).state.auxiliary.sum()))(1.),12.,atol=1e-13)
