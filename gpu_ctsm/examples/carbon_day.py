"""FATES land substeps + daily carbon-only allocation, with prescribed canopy geometry.

PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/carbon_day.py --gradient
Synthetic parameters/forcing; fixed canopy geometry and prescribed phenology.
"""
import argparse
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.biogeochem.respiration import MaintenanceParameters,storage_respiration_reduction,plant_maintenance_respiration
from gpu_ctsm.biogeochem.carbon_balance import accumulate_carbon_totals,daily_carbon_budget
from gpu_ctsm.state.carbon import CohortCarbonRates,CohortCarbonTotals,DailyCarbonState
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters,allometric_targets
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters,woody_allometry,allocation_targets
from gpu_ctsm.biogeochem.growth import GrowthAllometry,ReproductionParameters,allocate_phase_three
from gpu_ctsm.biogeochem.diameter import prepare_allometric_allocation
from gpu_ctsm.biogeochem.turnover import TurnoverParameters,carbon_total
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters
from gpu_ctsm.driver.evolving_land import evolving_land_step,EvolvingCoverParameters
from gpu_ctsm.driver.evolving_interval import evolving_interval_step,interval_proposal
from gpu_ctsm.driver.land import LandForcing,land_enthalpy
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays

DENSITY=jnp.array([.02,.03])  # individuals/m2 ground, same as the canopy example
DIAMETER=jnp.array([10.,15.])
HEIGHT=HeightParameters(1.1,.6,0.,30.)
LEAF=LeafParameters(.1,.8,.2,.6,2.,.02,30.)
WOOD=WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1)
LEAF_TARGETS=allometric_targets(DIAMETER,HEIGHT,LEAF,1.,0.,1.,1.,1.2,.5,height_mode=3,leaf_mode=2)
WOODY_TARGETS=woody_allometry(DIAMETER,HEIGHT,LEAF,WOOD,1.,0.,1.,height_mode=3,leaf_mode=2,wood_mode=3)
TARGETS=allocation_targets(LEAF_TARGETS,WOODY_TARGETS)
STORAGE=TARGETS.storage
GROWTH=GrowthAllometry(HEIGHT,LEAF,WOOD,1.,0.,1.,1.,1.,1.2,.5)
REPRODUCTION=ReproductionParameters(.1,.2,10.,.02,-2.)
PLANTS=CohortPlantState(DIAMETER,CohortCarbonPools(TARGETS.leaf[...,None]*jnp.array([.3,.4,.3]),
    TARGETS.fine_root,TARGETS.sapwood,TARGETS.structural,STORAGE,jnp.array([.01,.02])))
TURNOVER=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
REDUCTION=storage_respiration_reduction(PLANTS.carbon.storage,LEAF_TARGETS.flushed_leaf,.5,.8)
PARAMETERS=MaintenanceParameters(1e-6,2.,.7,.3,.01,.02,.2,True)
COVER=EvolvingCoverParameters(.05,SnowCoverParameters(.1,2.,100.))
TEMPLATE=CohortCarbonRates(*(jnp.zeros(2) for _ in range(3)))


def prepare_allocation(state):
    return prepare_allometric_allocation(state,HEIGHT,LEAF,WOOD,1.,0.,1.,1.,1.,1.2,.5,
        woody=True,height_mode=3,leaf_mode=2,wood_mode=3)


def grow_allocation(state,balance):
    return allocate_phase_three(state,GROWTH,REPRODUCTION,balance,2,
        height_mode=3,leaf_mode=2,wood_mode=3)


def integrate(state,record,vcmax=50.):
    def advance(old,elapsed,dt):
        inputs,transfer,physiology,sw=evaluate(vcmax25top=vcmax,return_problem=True,forcing=record,
            ground_temperature=old.land.soil.temperature[0],ground_humidity=record.specific_humidity,
            maintenance_factor=REDUCTION.factor)
        forcing=LandForcing(record.precipitation,0.,record.temperature,record.wind,jnp.sum(sw.ground_absorbed))
        out=evolving_land_step(GRID,old,HYDRAULICS,THERMAL,forcing,inputs,transfer,physiology,
            ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,COVER,jnp.full(3,forcing.ground_shortwave),
            jnp.array([.96,.99,.97]),phase_change_model=None)
        canopy=out.land.canopy.canopy
        respiration=plant_maintenance_respiration(PLANTS.carbon.sapwood,PLANTS.carbon.fine_root,
            canopy.cohorts.dark_respiration,out.land.canopy.energy.temperature,
            old.land.soil.temperature,ROOTS,REDUCTION.factor,PARAMETERS)
        rates=CohortCarbonRates(canopy.cohorts.gpp,respiration.total,respiration.nitrogen_fixation)
        proposal=interval_proposal(out,forcing,rates=rates)
        return proposal._replace(valid=proposal.valid&jnp.all(respiration.valid)&jnp.all(REDUCTION.valid))
    energy=lambda s:land_enthalpy(GRID,s.land,HYDRAULICS.porosity,THERMAL)
    return evolving_interval_step(advance,state,1800.,energy,maximum_timestep=900.,
        minimum_timestep=30.,max_attempts=32,rate_template=TEMPLATE)


def main(gradient=False):
    count=48;time=900.+1800.*jnp.arange(count)
    solar=jnp.maximum(0.,jnp.sin(2.*jnp.pi*(time/86400.-.25)))*600.
    fields=dict(temperature=jnp.where(solar>0.,300.,295.),pressure=jnp.full(count,101325.),
        specific_humidity=jnp.full(count,.014),wind=jnp.full(count,3.),height=jnp.full(count,30.),
        shortwave=solar,precipitation=jnp.zeros(count))
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    records=prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(solar>0.,400.,360.),declination=jnp.zeros(count))
    initial=EvolvingLandState(INITIAL_STORES,SnowCoverState(0.,0.,0.,0.),0.)
    state=initial;day=DailyCarbonState(*(jnp.zeros(2) for _ in range(4)))
    run=jax.jit(integrate);maximum_water=0.;maximum_energy=0.;accepted=0
    for i in range(count):
        out=run(state,jax.tree.map(lambda x:x[i],records))
        if not bool(out.valid):raise RuntimeError(f'interval {i}: failed={out.failed}, exhausted={out.exhausted}, elapsed={out.elapsed}')
        totals=CohortCarbonTotals(*out.integrated_rates)
        acc=accumulate_carbon_totals(day,totals,out.elapsed)
        if not bool(jnp.all(acc.valid)):raise RuntimeError(f'carbon buffer {i} invalid')
        day=acc.state;state=out.state;accepted+=int(out.accepted_steps)
        maximum_water=max(maximum_water,abs(float(out.water_residual)))
        maximum_energy=max(maximum_energy,abs(float(out.energy_residual)))
    budget=daily_carbon_budget(day,.25,STORAGE)
    if not bool(jnp.all(budget.valid)):raise RuntimeError('daily carbon accounting failed')
    stage=carbon_day_stage(PLANTS,day,TARGETS,TURNOVER,.25,1.,1,False,phase_two=True,prepare_allocation=prepare_allocation,growth_allocation=grow_allocation)
    if not bool(jnp.all(stage.valid)):raise RuntimeError('turnover/aging/allocation stage failed')
    np.testing.assert_allclose(carbon_total(stage.state.carbon)+carbon_total(stage.turnover.litter)+stage.pending_carbon,
        carbon_total(PLANTS.carbon)+budget.net,atol=1e-10)
    print('diameter correction (cm):',np.asarray(stage.diameter_correction.increment))
    print('stature growth (cm):',np.asarray(stage.state.diameter-PLANTS.diameter))
    print('growth attempts / rejections:',np.asarray(stage.growth_allocation.attempts),np.asarray(stage.growth_allocation.rejected_steps))
    print('48 FATES forcing intervals valid; accepted substeps:',accepted)
    print('daily GPP (kgC/m2 ground):',float(jnp.sum(DENSITY*budget.gross)))
    print('daily maintenance / growth respiration (kgC/m2):',float(jnp.sum(DENSITY*budget.maintenance)),float(jnp.sum(DENSITY*budget.growth)))
    print('pre-allocation NPP (kgC/m2):',float(jnp.sum(DENSITY*budget.net)))
    print('maintenance litter / pending later allocation (kgC/m2):',
        float(jnp.sum(DENSITY*carbon_total(stage.turnover.litter))),float(jnp.sum(DENSITY*stage.pending_carbon)))
    print('max daily carbon-stage residual (kgC/individual):',float(jnp.max(jnp.abs(stage.carbon_residual))))
    print('max water / energy residual:',maximum_water,maximum_energy)
    if gradient:
        record=jax.tree.map(lambda x:x[24],records)
        response=lambda vc:jnp.sum(DENSITY*integrate(initial,record,vc).integrated_rates.gross)
        value=jax.jit(jax.grad(response))(50.)
        evaluate_response=jax.jit(response);eps=.01
        numerical=(evaluate_response(50.+eps)-evaluate_response(50.-eps))/(2.*eps)
        np.testing.assert_allclose(value,numerical,rtol=5e-3,atol=1e-12)
        print('d(noon interval GPP)/d(vcmax25top), fixed initial soil:',float(value))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gradient',action='store_true')
    main(gradient=parser.parse_args().gradient)
