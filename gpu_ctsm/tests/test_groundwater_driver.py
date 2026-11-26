import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.groundwater import GroundwaterParameters
from gpu_ctsm.driver.water_cycle import water_cycle_step
from gpu_ctsm.driver.land import land_step
from gpu_ctsm.driver.soil_column import explicit_soil_state
from gpu_ctsm.biogeophys.soil_water import water_fluxes,matric_suction
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER,BOUNDARY
from test_land import INPUT,FORCING,TRANSFER,physiology

PARAMETERS=GroundwaterParameters(.01,1.5,.02,500.)
SOIL=explicit_soil_state(GRID,HYDRAULICS.porosity,jnp.full(4,298.),jnp.array([.65,.85,.98,1.]))
STATE=INITIAL._replace(soil=SOIL,aquifer=INITIAL.aquifer._replace(water_table_depth=.4))


def advance(state=STATE,slope=.01):
    return water_cycle_step(GRID,state,HYDRAULICS,THERMAL,BOUNDARY,ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,
        groundwater_parameters=PARAMETERS._replace(slope_degrees=slope))


def test_source_moisture_form_boundary_inside_and_below_soil():
    for depth in (.4,1.,5.):
        q=water_fluxes(SOIL.liquid,GRID,HYDRAULICS,0.,bottom='water_table',water_table_depth=depth)
        if depth<=1.:
            assert q[-1]==0.
        else:
            s=SOIL.liquid[-1]/(1000.*GRID.thickness[-1]*HYDRAULICS.porosity[-1])
            k=HYDRAULICS.saturated_conductivity[-1]*s**(2.*HYDRAULICS.exponent[-1]+3.)
            expected=k*(1.+matric_suction(SOIL.liquid,GRID,HYDRAULICS)[-1]/(1000.*(depth-GRID.centers[-1])))
            np.testing.assert_allclose(q[-1],expected,rtol=1e-14)


def test_coupled_shallow_table_water_heat_and_deep_baseline_return():
    shallow=jax.jit(advance)()
    assert shallow.valid
    assert shallow.soil.water.interface_flux[-1]==0.
    assert shallow.aquifer.table.aquifer_water_change==0.
    assert shallow.aquifer.drainage.layer_removal.sum()>0.
    assert abs(shallow.water_residual)<1e-8
    assert abs(shallow.aquifer.energy_residual)<1e-5
    deep=STATE._replace(soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,1.),
        aquifer=STATE.aquifer._replace(water=550.,water_table_depth=5.))
    out=jax.jit(advance)(deep)
    assert out.valid
    assert out.aquifer.drainage.aquifer_to_soil>0.
    assert out.aquifer.surface_water>0.
    assert out.drainage_surface.runoff>0.
    assert abs(out.water_residual)<1e-8
    assert abs(out.aquifer.energy_residual)<1e-5


def test_whole_land_energy_and_short_groundwater_trajectory_gradient():
    def land_run():
        return land_step(GRID,STATE,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,physiology,
            ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,phase_change_model=None,
            groundwater_parameters=PARAMETERS)
    out=jax.jit(land_run)()
    assert out.valid
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
    def trajectory(slope):
        def step(state,_):
            result=advance(state,slope)
            return result.state,result.valid
        state,valid=jax.lax.scan(step,STATE,jnp.arange(3))
        return state.aquifer.water_table_depth,jnp.all(valid)
    f=jax.jit(trajectory)
    assert f(.01)[1]
    derivative=jax.jit(jax.grad(lambda x:trajectory(x)[0]))(.01)
    eps=1e-5
    np.testing.assert_allclose(derivative,(f(.01+eps)[0]-f(.01-eps)[0])/(2*eps),rtol=1e-5,atol=1e-7)
    assert abs(derivative)>0.


def test_mixed_depth_batch_phase_equilibrium_and_source_crossing():
    from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
    from gpu_ctsm.state.soil import SoilState
    deep=STATE._replace(aquifer=STATE.aquifer._replace(water_table_depth=5.))
    batch=jax.tree.map(lambda a,b:jnp.stack((jnp.asarray(a),jnp.asarray(b))),STATE,deep)
    out=jax.jit(advance)(batch)
    assert np.all(out.valid) and out.state.soil.liquid.shape==(2,4)
    np.testing.assert_allclose(out.water_residual,0.,atol=1e-8)
    t=jnp.array([280.,278.,268.,280.])
    total=SOIL.liquid.at[2].set(.85*.45*GRID.thickness[2]*917.)
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    cold=STATE._replace(soil=SoilState(t,liquid,total-liquid))
    result=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,
        BOUNDARY._replace(soil_evaporation=0.,transpiration=0.),ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,groundwater_parameters=PARAMETERS,
        phase_change_model='clapp_hornberger'))(cold)
    assert result.valid
    assert result.state.soil.ice[2]>0.
    assert abs(result.aquifer.energy_residual)<1e-5
    # A recharge-driven deep-to-soil crossing keeps the physical recharge
    # in the aquifer, as in WaterTable before Drainage recomputes jwt.
    edge=STATE._replace(soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,1.),
        aquifer=STATE.aquifer._replace(water_table_depth=1.000001))
    crossed=jax.jit(advance)(edge)
    assert crossed.valid and crossed.aquifer.table.valid
    assert crossed.aquifer.table.depth<1.
    assert crossed.aquifer.table.aquifer_water_change>0.
    assert crossed.aquifer.drainage.layer_removal.sum()>0.
    assert crossed.aquifer.drainage.aquifer_to_soil==0.
    assert abs(crossed.water_residual)<1e-8
    assert abs(crossed.aquifer.energy_residual)<1e-5


def test_source_boundary_diagnostic_is_not_discarded_physical_water():
    dry=STATE._replace(
        soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,jnp.array([.65,.65,.2,.65])),
        aquifer=STATE.aquifer._replace(water_table_depth=.999))
    out=jax.jit(advance)(dry)
    assert out.valid
    assert out.aquifer.table.unresolved_recharge<0.
    assert out.soil.water.interface_flux[-1]==0.
    assert out.aquifer.table.aquifer_water_change==0.
    assert abs(out.water_residual)<1e-8
    assert abs(out.aquifer.energy_residual)<1e-5
    # Within-soil diagnostic recharge is not applied a second time to the
    # aquifer. The only aquifer withdrawal here is the reported baseflow part.
    np.testing.assert_allclose(out.state.aquifer.water-dry.aquifer.water,
        -out.aquifer.drainage.aquifer_removal,atol=1e-10)


def test_crossing_whole_land_energy_and_piecewise_gradient():
    edge=STATE._replace(soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,1.),
        aquifer=STATE.aquifer._replace(water_table_depth=1.001))
    def land_run():
        return land_step(GRID,edge,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,physiology,
            ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,phase_change_model=None,
            groundwater_parameters=PARAMETERS)
    out=jax.jit(land_run)()
    assert out.valid
    assert out.water.aquifer.table.depth<1.
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
    f=lambda z:advance(edge._replace(aquifer=edge.aquifer._replace(water_table_depth=z))).state.aquifer.water_table_depth
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(1.001),(f(1.001+eps)-f(1.001-eps))/(2*eps),
        rtol=1e-5,atol=1e-8)
