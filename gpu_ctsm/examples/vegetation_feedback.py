"""Multi-day evolving carbon -> geometry -> radiation/physiology -> carbon.

Leaf/soil temperatures and humidity are prescribed. Radiation uses vegetated
area; cohort fluxes retain actual ground footprints. No land energy/water
advance, canopy competition, phenology or historical spin-up is implied.
"""
import argparse
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters,allometric_targets
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters
from gpu_ctsm.biogeochem.growth import GrowthAllometry,ReproductionParameters,growth_targets,allocate_phase_three
from gpu_ctsm.biogeochem.diameter import prepare_allometric_allocation
from gpu_ctsm.biogeochem.turnover import TurnoverParameters,carbon_total
from gpu_ctsm.biogeochem.respiration import MaintenanceParameters,storage_respiration_reduction,plant_maintenance_respiration
from gpu_ctsm.biogeochem.carbon_balance import accumulate_carbon
from gpu_ctsm.biogeophys.vegetation_geometry import CrownParameters,LeafAreaParameters,cohort_geometry
from gpu_ctsm.biogeophys.rates import RateParameters
from gpu_ctsm.driver.vegetation_canopy import CanopyOptics,CanopyTraits,LeafEnvironment,vegetation_canopy
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.carbon import CohortPlantState,CohortCarbonPools,CohortCarbonRates,DailyCarbonState

ALL=GrowthAllometry(HeightParameters(1.1,.6,0.,30.),LeafParameters(.1,.8,.2,.6,2.,.02,30.),
    WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1),1.,0.,1.,1.,1.,1.2,.5)
CROWN=CrownParameters(.5,1.,.1,.5,1.2)
AREA=LeafAreaParameters(.04,.00963,2.43,.1)
WIDTHS=jnp.array([.5,1.,2.])
DENSITY=jnp.array([.02,.03]);DIAMETER=jnp.array([10.,15.])
MODES=dict(height_mode=3,leaf_mode=2,wood_mode=3)
TARGETS=growth_targets(DIAMETER,ALL,**MODES).mass
INITIAL=CohortPlantState(DIAMETER,CohortCarbonPools(TARGETS[:,0,None]*jnp.array([.3,.4,.3]),
    TARGETS[:,1],TARGETS[:,2],TARGETS[:,4],TARGETS[:,3],jnp.array([.01,.02])))
REPRO=ReproductionParameters(.1,.2,10.,.02,-2.)
TURNOVER=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
MAINTENANCE=MaintenanceParameters(1e-6,2.,.7,.3,.01,.02,.2,True)
OPTICS=CanopyOptics(*(jnp.tile(jnp.array(x),(2,1)) for x in ([.1,.4],[.15,.3],[.05,.3],[.01,.2])),
    jnp.full(2,.1),jnp.full(2,.8),jnp.array([.12,.24]),jnp.array([.1,.2]))
RATES=RateParameters(65330.,43540.,149250.,152040.,485.,495.,10000.,8.,4.1)
ROOTS=jnp.array([.5,.3,.2]);SOIL_T=jnp.array([297.,296.,295.])


class FeedbackDay(NamedTuple):
    gross: jax.Array
    maintenance: jax.Array
    growth_respiration: jax.Array
    litter: jax.Array
    pending: jax.Array
    carbon_residual: jax.Array
    diameter: jax.Array
    lai: jax.Array
    cover: jax.Array
    valid: jax.Array


def prepare(s):
    el,er,es=(1.,1.,1.) if s.phenology is None else (
        s.phenology.leaf_elongation,s.phenology.root_elongation,s.phenology.stem_elongation)
    return prepare_allometric_allocation(s,ALL.height,ALL.leaf,ALL.woody,ALL.canopy_trim,
        ALL.crown_reduction,el,er,es,ALL.root_to_leaf,ALL.storage_cushion,woody=True,**MODES)


def grow(s,b):
    p=ALL;status=2
    if s.phenology is not None:
        p=p._replace(leaf_elongation=s.phenology.leaf_elongation,
            root_elongation=s.phenology.root_elongation,stem_elongation=s.phenology.stem_elongation)
        status=s.phenology.status
    return allocate_phase_three(s,p,REPRO,b,status,**MODES)


def trajectory(vcmax=50.,*,days=2,freeze_geometry=False):
    traits=CanopyTraits(vcmax,83.5,1e6,1.5,.00963,2.43,2.525e-6,RATES)
    def day(plants,_):
        physiological_state=INITIAL if freeze_geometry else plants
        lr=allometric_targets(plants.diameter,ALL.height,ALL.leaf,1.,0.,1.,1.,1.2,.5,height_mode=3,leaf_mode=2)
        reduction=storage_respiration_reduction(plants.carbon.storage,lr.flushed_leaf,.5,.8)
        def interval(carry,i):
            buffer,valid=carry
            time=900.+1800.*i;coszen=jnp.sin(2.*jnp.pi*(time/86400.-.25))
            solar=jnp.maximum(0.,coszen)*600.
            t=jnp.where(solar>0.,300.,295.)
            env=LeafEnvironment(t,.014,101325.,40.,21000.,100.,.8,coszen,
                solar*jnp.array([.4,.3]),solar*jnp.array([.15,.15]))
            canopy=vegetation_canopy(physiological_state,DENSITY,ALL,CROWN,AREA,.5,WIDTHS,
                OPTICS,traits,env,reduction.factor,height_mode=3,leaf_mode=2,tolerance_pa=1e-6)
            mr=plant_maintenance_respiration(plants.carbon.sapwood,plants.carbon.fine_root,
                canopy.canopy.cohorts.dark_respiration,t,SOIL_T,ROOTS,reduction.factor,MAINTENANCE)
            accumulation=accumulate_carbon(buffer,CohortCarbonRates(canopy.canopy.cohorts.gpp,mr.total,mr.nitrogen_fixation),1800.)
            return (accumulation.state,valid&canopy.valid&jnp.all(mr.valid)&jnp.all(accumulation.valid)),None
        buffer=DailyCarbonState(*(jnp.zeros(2) for _ in range(4)))
        (buffer,valid),_=jax.lax.scan(jax.checkpoint(interval),(buffer,jnp.all(reduction.valid)),jnp.arange(48))
        prepared=prepare(plants)
        stage=carbon_day_stage(plants,buffer,prepared.targets,TURNOVER,.25,1.,1,False,
            phase_two=True,prepare_allocation=prepare,growth_allocation=grow)
        geometry=cohort_geometry(stage.state,ALL,CROWN,AREA,.5,vcmax,jnp.sum(WIDTHS),height_mode=3,leaf_mode=2)
        diagnostics=FeedbackDay(stage.budget.gross,stage.budget.maintenance,stage.budget.growth,
            carbon_total(stage.turnover.litter),stage.pending_carbon,stage.carbon_residual,
            stage.state.diameter,geometry.lai,jnp.sum(DENSITY*geometry.crown_area),valid&jnp.all(stage.valid)&jnp.all(geometry.valid))
        return stage.state,diagnostics
    return jax.lax.scan(jax.checkpoint(day),INITIAL,None,length=days)


def main(days=2,gradient=False):
    state,out=jax.jit(lambda vc:trajectory(vc,days=days))(50.)
    if not bool(jnp.all(out.valid)):raise RuntimeError(f'feedback trajectory invalid: {out.valid}')
    residual=carbon_total(state.carbon)-carbon_total(INITIAL.carbon)+jnp.sum(
        out.maintenance+out.growth_respiration+out.litter+out.pending-out.gross,axis=0)
    np.testing.assert_allclose(residual,0.,atol=1e-10)
    frozen_state,frozen=jax.jit(lambda vc:trajectory(vc,days=days,freeze_geometry=True))(50.)
    if not bool(jnp.all(frozen.valid)):raise RuntimeError('frozen-geometry comparison invalid')
    difference=jnp.sum(DENSITY*(out.gross[-1]-frozen.gross[-1]))
    if days>1 and abs(float(difference))<1e-12:raise RuntimeError('next-day geometry did not affect GPP')
    print('valid feedback days:',days)
    print('daily GPP (kgC/m2 patch):',np.asarray(jnp.sum(out.gross*DENSITY,axis=-1)))
    print('final diameter (cm) / LAI:',np.asarray(state.diameter),np.asarray(out.lai[-1]))
    print('final vegetated footprint fraction:',float(out.cover[-1]))
    print('last-day GPP difference from frozen geometry (kgC/m2):',float(difference))
    print('max carbon trajectory residual (kgC/individual):',float(jnp.max(jnp.abs(residual))))
    if gradient:
        def response(vc):return jnp.sum(DENSITY*trajectory(vc,days=days)[0].carbon.leaf.sum(axis=-1))
        value=jax.jit(jax.grad(response))(50.)
        f=jax.jit(response);eps=.01;numerical=(f(50.+eps)-f(50.-eps))/(2*eps)
        np.testing.assert_allclose(value,numerical,rtol=5e-3,atol=1e-10)
        print('d(final leaf carbon)/d(Vcmax25top), AD / finite difference:',float(value),float(numerical))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--days',type=int,default=2)
    parser.add_argument('--gradient',action='store_true');args=parser.parse_args()
    if args.days<1:parser.error('--days must be positive')
    main(args.days,args.gradient)
