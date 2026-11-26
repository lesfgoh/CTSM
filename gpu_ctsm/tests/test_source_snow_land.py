import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.state.snow_optics import cold_snow_optical_memory
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.biogeophys.snow_layers import layered_snow_step
from gpu_ctsm.biogeophys.snow_area import covered_snow_step
from gpu_ctsm.driver.source_snow_land import source_fractional_land_step,finish_source_snow_land_step
from gpu_ctsm.driver.snow_topology import SnowTopologyParameters
from test_fractional_land import STATE,SURFACES
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

PARAMETERS=SnowTopologyParameters(jnp.array([.01,.02,.05,.1,.2]),
    jnp.array([.03,.1,.2,.5,1.]),jnp.array([.02,.05,.1,.3,1.]),54.)
ACTIVE=jnp.array([True,True,False,False,False])
MEMORY=cold_snow_optical_memory(ACTIVE,54.)
LAYERED=STATE._replace(snow=SnowLayers(jnp.array([6.,6.,0.,0.,0.]),
    enthalpy(jnp.array([268.,270.,273.15,273.15,273.15]),0.,jnp.array([6.,6.,0.,0.,0.])),
    jnp.array([.018,.018,0.,0.,0.])))


def advance(heat=1.):
    surfaces=SURFACES._replace(absorbed_shortwave=SURFACES.absorbed_shortwave*heat)
    return source_fractional_land_step(GRID,LAYERED,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(surfaces.fraction*surfaces.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,surfaces,
        snow_memory=MEMORY,topology_parameters=PARAMETERS,phase_change_model=None)


def test_fixed_thermal_identity_and_refreezing_diagnostic():
    water=jnp.array([6.,24.,0.]);depth=jnp.array([.02,.08,0.])
    state=SnowLayers(water,enthalpy(jnp.full(3,260.),0.,water),depth)
    out=jax.jit(lambda s:layered_snow_step(s,0.,0.,260.,260.,0.,60.,remap_layers=False))(state)
    assert out.valid&~out.remapped
    np.testing.assert_allclose(out.state.water,water,atol=1e-12)
    np.testing.assert_allclose(out.state.depth,depth,atol=1e-12)
    equal=layered_snow_step(state,0.,0.,260.,260.,0.,60.)
    assert equal.valid&equal.remapped
    assert not jnp.array_equal(equal.state.water,out.state.water)
    mixture=SnowLayers(jnp.array([10.5,0.,0.]),enthalpy(273.15,jnp.array([.5,0.,0.]),jnp.array([10.,0.,0.])),jnp.array([.05,0.,0.]))
    def freeze(heat):return layered_snow_step(mixture,0.,0.,273.15,273.15,heat,60.,remap_layers=False)
    frozen=jax.jit(freeze)(-100.)
    assert frozen.valid and frozen.refreeze_rate[0]>0
    np.testing.assert_allclose(frozen.refreeze_rate[0],100./333700.,rtol=1e-12)
    np.testing.assert_allclose(jax.grad(lambda q:freeze(q).refreeze_rate[0])(-100.),-1./333700.,rtol=1e-12)
    fraction=.25
    covered=covered_snow_step(jax.tree.map(lambda x:x*fraction,mixture),fraction,0.,0.,273.15,
        273.15,-25.,60.,remap_layers=False)
    assert covered.valid
    np.testing.assert_allclose(covered.refreeze_rate,fraction*frozen.refreeze_rate,rtol=1e-12)


def test_coupled_source_topology_after_real_land_heat_root():
    out=jax.jit(advance)()
    assert out.valid&out.land.valid
    assert not out.land.water.snow.remapped
    assert out.topology.combination.merges>0
    assert out.topology.division.splits>0
    assert abs(out.land.water.water_residual)<1e-8
    assert abs(out.land.energy_residual)<1e-4
    assert out.memory.radius.shape==(5,)
    np.testing.assert_allclose(jnp.sum(out.memory.aerosol,axis=0)+out.topology.removal.aerosol_removed,
                               jnp.sum(MEMORY.aerosol,axis=0),atol=1e-20)
    assert jnp.all(out.refreeze_rate>=0)
    response=lambda heat:advance(heat).land.state.soil.temperature[0]
    analytic=jax.jit(jax.grad(response))(1.)
    f=jax.jit(response);eps=1e-4
    fd=(f(1.+eps)-f(1.-eps))/(2*eps)
    np.testing.assert_allclose(analytic,fd,rtol=2e-4,atol=1e-7)


from test_snow_optical_proposal import tables


def test_real_heat_topology_grain_optics_and_atomic_clock_record(tables):
    from typing import NamedTuple
    from gpu_ctsm.driver.source_snow_land import prepare_source_snow_optics
    from gpu_ctsm.driver.snow_optics import commit_snow_clocked_interval
    from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
    from test_radiation_clock import prepare as prepare_canopy
    class Interval(NamedTuple):
        state: object
        valid: jax.Array
        completed: jax.Array
    rad,fits,params=tables
    out=jax.jit(advance)()
    proposal=jax.jit(lambda result:prepare_source_snow_optics(result,GRID,17,.4,.4,.7,
        FORCING.air_temperature,1800.,fits,params,rad,shape='hexagonal_plate',bc_internal=True,
        dust_internal=False))(out)
    assert proposal.valid
    geometry=prepare_canopy().radiation_geometry
    clock=cold_radiation_clock(geometry,ground=proposal.ground,snow_capacity=5)
    candidate=geometry._replace(ground_albedo_direct=proposal.ground.direct,
                                ground_albedo_diffuse=proposal.ground.diffuse)
    interval=Interval(out.land.state,out.valid,jnp.asarray(True))
    result=jax.jit(commit_snow_clocked_interval)(interval,LAYERED,MEMORY,clock,candidate,True,proposal)
    assert result.committed&result.clock.snow_initialized
    assert abs(out.land.energy_residual)<1e-4
    np.testing.assert_allclose(result.memory.radius,proposal.memory.radius)
    np.testing.assert_allclose(result.clock.snow.absorption,proposal.radiation.absorption)
    failed=commit_snow_clocked_interval(interval._replace(completed=False),LAYERED,MEMORY,
        clock,candidate,True,proposal)
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.interval.state,LAYERED)
    jax.tree.map(np.testing.assert_array_equal,failed.memory,MEMORY)


def test_actual_land_collapse_and_snow_free_records_close_journals():
    def run(state,memory,dt,surfaces):
        return source_fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
            FORCING._replace(ground_shortwave=jnp.sum(surfaces.fraction*surfaces.absorbed_shortwave)),
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,surfaces,
            snow_memory=memory,topology_parameters=PARAMETERS,phase_change_model=None)
    tiny=LAYERED._replace(snow=SnowLayers(jnp.array([.5,0.,0.,0.,0.]),
        enthalpy(268.,0.,jnp.array([.5,0.,0.,0.,0.])),jnp.array([.02,0.,0.,0.,0.])))
    memory=cold_snow_optical_memory(jnp.array([True,False,False,False,False]),54.)
    out=jax.jit(run)(tiny,memory,60.,SURFACES)
    assert out.valid&out.topology.removal.collapsed
    assert out.thermal_transfer.surface_water>0
    assert abs(out.land.water.water_residual)<1e-8 and abs(out.land.energy_residual)<1e-4
    empty=LAYERED._replace(snow=jax.tree.map(jnp.zeros_like,LAYERED.snow))
    bare=SURFACES._replace(fraction=jnp.array([.8,0.,.2]))
    out=jax.jit(run)(empty,cold_snow_optical_memory(jnp.zeros(5,bool),54.),60.,bare)
    assert out.valid and not jnp.any(out.topology.state.active)
    assert abs(out.land.energy_residual)<1e-4


def test_existing_unresolved_pack_bypasses_resolved_topology():
    from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
    soil=LAYERED.soil
    temperature=soil.temperature.at[0].set(268.)
    total=soil.liquid+soil.ice
    liquid=supercooled_liquid(temperature,total,HYDRAULICS.porosity,GRID.thickness,120.,4.)
    state=LAYERED._replace(soil=soil._replace(temperature=temperature,liquid=liquid,ice=total-liquid),
        snow=SnowLayers(jnp.array([.5,0.,0.,0.,0.]),enthalpy(268.,0.,jnp.array([.5,0.,0.,0.,0.])),
            jnp.array([.005,0.,0.,0.,0.])))
    memory=cold_snow_optical_memory(jnp.zeros(5,bool),54.,unresolved_snow_water=.5)
    def run():
        return source_fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
            FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,60.,INTERCEPTION,AQUIFER,SURFACES,
            snow_memory=memory,topology_parameters=PARAMETERS,phase_change_model='clapp_hornberger',
            unresolved_snow_mask=True)
    out=jax.jit(run)()
    assert out.valid&out.land.water.unresolved_snow_mask
    assert jnp.sum(out.land.state.snow.water)>0
    assert not jnp.any(out.topology.state.active)
    assert jnp.all(out.memory.radius==0)
    assert abs(out.land.water.water_residual)<1e-8 and abs(out.land.energy_residual)<1e-4
