"""Source-ordered soil stage, persistent truncation sinks and atomic rollback."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_soil_transport import inputs
from gpu_ctsm.state.soil_biogeochemistry import SoilBiogeochemistryCheckpoint
from gpu_ctsm.biogeochem.organic_transport import OrganicMixingParameters
from gpu_ctsm.driver.soil_biogeochemistry import SoilDrainageForcing,soil_biogeochemistry_step


def setup():
    pools,f,p,g=inputs()
    # Explicitly different post-drainage snapshot and one extra physical layer.
    water=SoilDrainageForcing(jnp.array([8.,40.,80.,100.]),jnp.array([0.,.1,.3,.6,1.1]),
        jnp.array([.1,.2,.3,.5]),.002,.001)
    return SoilBiogeochemistryCheckpoint(pools,jnp.array([.1,.2,.3]),jnp.array([.01,.02,.03])),f,p,g,water


def run(checkpoint,f,p,g,water,supplemental=True):
    return soil_biogeochemistry_step(checkpoint,f,p,g,OrganicMixingParameters(1e-7,3e-7,2.),
        5.,4.,3,1800.,water,.4,supplemental_nitrogen=supplemental)


@pytest.mark.parametrize('supplemental',[False,True])
def test_connected_soil_stage_and_independent_whole_column_receipts(supplemental):
    checkpoint,f,p,g,w=setup()
    f=f._replace(carbon_litter=jnp.full((3,3),1e-6),nitrogen_litter=jnp.full((3,3),1e-8),
        ammonium_import=jnp.full(3,1e-8),nitrate_import=jnp.full(3,2e-8))
    out=jax.jit(lambda c:run(c,f,p,g,w,supplemental))(checkpoint)
    assert out.committed and out.leaching.drainage_export>0. and out.leaching.runoff_export>0.
    assert abs(out.carbon_residual)<1e-10 and abs(out.nitrogen_residual)<1e-11
    np.testing.assert_array_equal(out.checkpoint.pools.nitrogen.ammonium,out.reaction_transport.state.nitrogen.ammonium)
    np.testing.assert_array_equal(out.checkpoint.pools.nitrogen.nitrate,out.leaching.nitrate)
    np.testing.assert_array_equal(out.checkpoint.carbon_truncation,checkpoint.carbon_truncation)
    # Fresh imports entered after competition, but are present for post-drainage leaching.
    np.testing.assert_allclose(out.leaching.total_water,jnp.sum(w.liquid),rtol=1e-15)
    assert out.leaching.total_water!=jnp.sum(f.soil.liquid)


def test_linked_tiny_pools_move_into_persistent_sinks_not_out_of_mass_accounting():
    checkpoint,f,p,g,w=setup()
    pools=checkpoint.pools
    pools=pools._replace(carbon=pools.carbon.at[:,0].set(1e-10),
        nitrogen=pools.nitrogen._replace(organic=pools.nitrogen.organic.at[:,0].set(1e-11)))
    checkpoint=checkpoint._replace(pools=pools)
    out=run(checkpoint,f,p,g,w)
    assert out.committed
    np.testing.assert_array_equal(out.checkpoint.pools.carbon[:,0],0.)
    np.testing.assert_array_equal(out.checkpoint.pools.nitrogen.organic[:,0],0.)
    assert jnp.all(out.checkpoint.carbon_truncation>checkpoint.carbon_truncation)
    assert jnp.all(out.checkpoint.nitrogen_truncation>checkpoint.nitrogen_truncation)
    assert abs(out.carbon_residual)<1e-10 and abs(out.nitrogen_residual)<1e-11
    again=run(out.checkpoint,f,p,g,w)
    assert again.committed
    np.testing.assert_array_equal(again.checkpoint.carbon_truncation,out.checkpoint.carbon_truncation)


@pytest.mark.parametrize('failure',['dry','grid','oxygen','sink'])
def test_final_failure_rolls_back_all_pools_and_cumulative_sinks(failure):
    c,f,p,g,w=setup()
    if failure=='dry':w=w._replace(liquid=jnp.zeros(4))
    if failure=='grid':w=w._replace(interfaces=w.interfaces.at[1].set(.09),thickness=jnp.array([.09,.21,.3,.5]))
    if failure=='oxygen':f=f._replace(oxygen=f.oxygen._replace(concentration=jnp.full(3,jnp.nan)))
    if failure=='sink':c=c._replace(carbon_truncation=c.carbon_truncation.at[0].set(jnp.nan))
    out=run(c,f,p,g,w)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,c)


def test_repeated_soil_steps_and_conditional_gradients_through_drainage():
    c,f,p,g,w=setup()
    def trajectory(scale):
        def step(c,_):
            out=run(c,f,p,g,w._replace(drainage=w.drainage*scale))
            return out.checkpoint,out.committed
        return jax.lax.scan(step,c,None,length=4)
    final,flags=jax.jit(trajectory)(1.)
    assert jnp.all(flags)
    objective=lambda x:jnp.sum(trajectory(x)[0].pools.nitrogen.nitrate*g.thickness)
    derivative=jax.jit(jax.grad(objective))(1.);eps=1e-3
    np.testing.assert_allclose(derivative,(objective(1+eps)-objective(1-eps))/(2*eps),rtol=2e-6,atol=1e-12)
    assert derivative<0.
    assert jnp.all(jax.vmap(lambda scale:run(c,f,p,g,w._replace(drainage=w.drainage*scale)).committed)(jnp.array([.5,1.])))


def test_real_reaction_roundoff_is_deferred_to_source_precision_and_journaled():
    c,f,p,g,w=setup();s=c.pools
    # With no SOM mineralization, limited microbes/nitrifiers exhaust NH4.
    s=s._replace(carbon=s.carbon.at[:,3:].set(0.),nitrogen=s.nitrogen._replace(
        organic=s.nitrogen.organic.at[:,3:].set(0.)))
    def scaled(scale):
        return s._replace(nitrogen=s.nitrogen._replace(ammonium=s.nitrogen.ammonium*scale,
            nitrate=s.nitrogen.nitrate*scale))
    # Keep the scale dynamic: the example exercises compiled subtraction
    # roundoff, rather than a compiler's constant-folded diagnostic.
    out=jax.jit(lambda scale:run(c._replace(pools=scaled(scale)),f,p,g,w,supplemental=False))(1e-10)
    assert out.reaction_transport.reactions.flux_valid
    assert jnp.any(out.reaction_transport.reactions.state_after_reactions.nitrogen.ammonium<0.)
    assert out.committed
    assert jnp.any(out.precision.mineral_import>0.)
    assert jnp.all(out.checkpoint.pools.nitrogen.ammonium>=0.)
    assert abs(out.nitrogen_residual)<1e-11
    from gpu_ctsm.driver.soil_transport import soil_reaction_transport_step
    strict=jax.jit(lambda scale:soil_reaction_transport_step(scaled(scale),f,p,g,OrganicMixingParameters(1e-7,3e-7,2.),
        5.,4.,3,1800.,supplemental_nitrogen=False))(1e-10)
    assert not strict.committed
    jax.tree.map(np.testing.assert_array_equal,strict.state,scaled(1e-10))
