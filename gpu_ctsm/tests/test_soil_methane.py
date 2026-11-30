"""Lagged oxygen -> actual soil C/N -> methane, with one coupled selection."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_soil_biogeochemistry import setup as soil_setup
from test_methane_storage import setup as gas_setup
from gpu_ctsm.biogeochem.organic_transport import OrganicMixingParameters
from gpu_ctsm.driver.soil_biogeochemistry import finish_soil_biogeochemistry
from gpu_ctsm.driver.soil_methane import SoilMethaneCheckpoint,SoilMethaneSoilReceipt,propose_soil_reaction,soil_methane_step
R=json.loads((Path(__file__).parents[1]/'fixtures/methane_tws_mapping_reference.json').read_text())


def setup():
    soil,rf,sp,grid,water=soil_setup();gas,gf,gp,stores=gas_setup()
    rf=rf._replace(soil=rf.soil._replace(porosity=gf.soil.porosity,exponent=gf.soil.exponent,organic_matter=gf.soil.organic_matter))
    water=water._replace(liquid=stores.soil_liquid[0],thickness=jnp.array([.1,.2,.3,.5]),interfaces=jnp.array([0.,.1,.3,.6,1.1]))
    return SoilMethaneCheckpoint(soil,gas),rf,sp,grid,water,gf,gp,stores


def run(c,rf,sp,grid,water,gf,gp,stores,soil_receipt=None):
    return soil_methane_step(c,rf,sp,grid,OrganicMixingParameters(1e-7,3e-7,2.),5.,4.,3,1800.,water,.4,
        gf,gp,stores,jnp.ones(1),0.,1.,0,.9,R['slope'],R['intercept'],0.,.002,9.,30.*86400.,2.,10.*86400.,supplemental_nitrogen=True,
        soil_receipt=soil_receipt)


def test_staged_soil_reaction_matches_coupled_step():
    c, rf, sp, grid, water, gf, gp, stores = args = setup()
    proposal = propose_soil_reaction(
        c, rf, sp, grid, OrganicMixingParameters(1e-7, 3e-7, 2.),
        5., 4., 3, 1800., gf.soil.suction, supplemental_nitrogen=True)
    forcing, reaction, valid = proposal
    soil = finish_soil_biogeochemistry(c.soil, forcing, grid, 1800., water, .4, reaction)
    staged = run(*args, soil_receipt=SoilMethaneSoilReceipt(forcing, valid, soil))
    coupled = run(*args)
    assert staged.committed and coupled.committed
    jax.tree.map(np.testing.assert_array_equal, staged, coupled)


def test_coupled_lagged_oxygen_and_actual_soil_sources_drive_gas():
    args=setup();out=jax.jit(run)(*args)
    assert out.committed
    reaction=out.soil.reaction_transport.reactions
    np.testing.assert_array_equal(reaction.scalars.oxygen,jnp.ones(3))
    gas_column=out.gas.gas.gas.column
    # Production uses actual soil HR, not caller's unrelated synthetic totals.
    expected=jnp.sum(reaction.carbon.respiration*args[3].thickness[:,None])/12.011
    np.testing.assert_allclose(gas_column.unsaturated.production.scaled_respiration,expected,rtol=1e-13)
    assert abs(out.carbon_residual)<1e-10 and abs(out.nitrogen_residual)<1e-10 and abs(out.oxygen_residual)<1e-10
    assert jnp.any(out.checkpoint.soil.pools.carbon!=args[0].soil.pools.carbon)


def test_caller_cannot_replace_checkpoint_oxygen_with_synthetic_demand_or_stress():
    args=list(setup());base=run(*args)
    rf=args[1]
    args[1]=rf._replace(oxygen=rf.oxygen._replace(consumption=jnp.full(3,100.),concentration=jnp.full(3,100.)),
        decomposition_oxygen_stress=jnp.full(3,.2))
    changed=run(*args)
    assert changed.committed
    jax.tree.map(np.testing.assert_array_equal,base.checkpoint,changed.checkpoint)


@pytest.mark.parametrize('failure',['soil','gas','post_snapshot'])
def test_failed_soil_gas_or_snapshot_restores_all_pools_and_history(failure):
    args=list(setup());old=args[0]
    if failure=='soil':args[1]=args[1]._replace(ammonium_import=jnp.full(3,-1.))
    if failure=='gas':args[5]=args[5]._replace(atmosphere=jnp.array([jnp.nan,8.6]))
    if failure=='post_snapshot':args[4]=args[4]._replace(liquid=args[4].liquid.at[0].add(1.))
    out=run(*args)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,old)


def test_two_records_feed_new_oxygen_back_into_next_soil_and_differentiate():
    args=list(setup());old=args[0]
    def response(delta):
        rf=args[1]._replace(soil=args[1].soil._replace(temperature=args[1].soil.temperature+delta))
        first=run(old,rf,*args[2:])
        second=run(first.checkpoint,rf,*args[2:])
        return first,second
    first,second=response(0.)
    assert first.committed and second.committed
    stress=first.checkpoint.gas.gas.oxygen.unsaturated_stress
    np.testing.assert_allclose(second.soil.reaction_transport.reactions.scalars.oxygen,jnp.maximum(stress,args[2].scalars.minimum_oxygen),rtol=1e-14)
    objective=lambda delta:jnp.sum(response(delta)[1].checkpoint.soil.pools.carbon)
    derivative=jax.jit(jax.grad(objective))(0.);eps=1e-3
    np.testing.assert_allclose(derivative,(objective(eps)-objective(-eps))/(2*eps),rtol=2e-6,atol=1e-8)
    assert jnp.isfinite(derivative) and derivative<0.
