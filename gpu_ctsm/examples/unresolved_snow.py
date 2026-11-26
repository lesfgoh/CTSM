"""Synthetic FATES pond freezing and unresolved-snow persistence/thaw.

PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/unresolved_snow.py
Add --collapse to start with a resolved pack below the source depth threshold.
Add --substeps to refine snow/pond transition intervals.
Radiation/weather/parameters are illustrative; no historical replay claim.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.land import LandForcing
from gpu_ctsm.driver.evolving_land import evolving_land_step,EvolvingCoverParameters
from gpu_ctsm.driver.evolving_interval import evolving_interval_step,interval_proposal,SNOW_COLLAPSES
from gpu_ctsm.driver.land import land_enthalpy
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.hydrology import SurfaceWater,SnowLayers
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters
from gpu_ctsm.biogeophys.phase_change import supercooled_liquid,enthalpy


def main(collapse=False,substeps=False):
    count=16
    cold=jnp.arange(count)<2
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    fields=dict(temperature=jnp.where(cold,268.,298.),pressure=jnp.full(count,101325.),
        specific_humidity=jnp.where(cold,.001,.014),wind=jnp.full(count,3.),
        height=jnp.full(count,30.),shortwave=jnp.where(cold,0.,300.),precipitation=jnp.zeros(count))
    records=prepare_arrays(32400.+1800.*jnp.arange(count),fields,0.,0.,policy,
        longwave=jnp.where(cold,240.,400.),declination=jnp.zeros(count))
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL_STORES.soil.liquid
    liquid=supercooled_liquid(t,total,HYDRAULICS.porosity,GRID.thickness,120.,4.)
    stores=INITIAL_STORES._replace(soil=SoilState(t,liquid,total-liquid),
        surface=SurfaceWater(2.,0.),snow=SnowLayers(jnp.zeros(3),jnp.zeros(3),jnp.zeros(3)))
    state=EvolvingLandState(stores,SnowCoverState(0.,0.,0.,0.),0.)
    if collapse:
        snow=SnowLayers(jnp.array([.2,0.,0.]),jnp.array([enthalpy(268.,0.,.2),0.,0.]),jnp.array([.001,0.,0.]))
        state=EvolvingLandState(stores._replace(surface=SurfaceWater(0.,0.),snow=snow),
            SnowCoverState(.2,.2,.005,.2),0.,False)
    parameters=EvolvingCoverParameters(.05,SnowCoverParameters(.1,2.,100.))
    def advance(state,record,dt):
        inputs,transfer,physiology,shortwave=evaluate(return_problem=True,forcing=record,
            ground_temperature=state.land.soil.temperature[0],ground_humidity=record.specific_humidity)
        sw=jnp.sum(shortwave.ground_absorbed)
        forcing=LandForcing(0.,0.,record.temperature,record.wind,sw)
        out=evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
            forcing,inputs,transfer,physiology,
            ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,parameters,jnp.full(3,sw),
            jnp.array([.96,.99,.97]),phase_change_model='clapp_hornberger',pond_freezing=True)
        return out,forcing
    def interval(state,record):
        # Weather/radiation are held over each supplied half-hour record.
        # A time-varying preparation callback can use elapsed here instead.
        def proposal(old,elapsed,dt):return interval_proposal(*advance(old,record,dt))
        energy=lambda s:land_enthalpy(GRID,s.land,HYDRAULICS.porosity,THERMAL)
        return evolving_interval_step(proposal,state,1800.,energy,
            minimum_timestep=30.,max_attempts=64)
    step=jax.jit(interval if substeps else lambda s,r:advance(s,r,1800.)[0])
    worst_water=0.;worst_energy=0.;saw_unresolved=False;saw_collapse=False;accepted=0;rejected=0
    for i in range(count):
        out=step(state,jax.tree.map(lambda x:x[i],records))
        if not bool(out.valid):
            if substeps:
                raise RuntimeError(f'step {i}: failed={out.failed}, exhausted={out.exhausted}, '
                    f'elapsed={out.elapsed}, water={out.water_residual}, energy={out.energy_residual}')
            raise RuntimeError(f'step {i}: land={out.land.valid}, water={out.land.water.valid}, cover={out.cover_update.valid}, energy={out.energy_residual}')
        state=out.state
        saw_unresolved=saw_unresolved or bool(state.unresolved_snow)
        if substeps:
            saw_collapse=saw_collapse or bool(jnp.any(out.trace.accepted&((out.trace.event&SNOW_COLLAPSES)!=0)))
            accepted+=int(out.accepted_steps)
            rejected+=int(jnp.sum(out.trace.used&~out.trace.accepted))
        else:saw_collapse=saw_collapse or bool(out.land.water.snow_collapse.mask)
        worst_water=max(worst_water,abs(float(out.water_residual)))
        worst_energy=max(worst_energy,abs(float(out.energy_residual)))
    if not saw_unresolved:raise RuntimeError('example failed to exercise unresolved snow')
    if collapse and not saw_collapse:raise RuntimeError('example failed to exercise pack collapse')
    if bool(state.unresolved_snow) or float(state.land.snow.water.sum())>1e-10:
        raise RuntimeError('example failed to complete melt-out')
    if float(state.cover.integrated_snow)!=0.:
        raise RuntimeError('example retained snow history after melt-out')
    print('16 FATES '+('pack-collapse' if collapse else 'pond-freeze')+'/unresolved-snow steps valid')
    print('final unresolved flag:',bool(state.unresolved_snow))
    print('final snow water (mm):',float(state.land.snow.water.sum()))
    print('max water residual (mm):',worst_water)
    print('max energy residual (W/m2):',worst_energy)
    if substeps:print('accepted/rejected substeps:',accepted,rejected)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collapse',action='store_true',help='start with a resolved pack below the source depth threshold')
    parser.add_argument('--substeps',action='store_true',help='refine snow/pond transitions within each forcing record')
    args=parser.parse_args()
    main(collapse=args.collapse,substeps=args.substeps)
