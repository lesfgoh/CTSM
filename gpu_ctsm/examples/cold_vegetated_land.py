"""Two fixed-cohort cold land records with explicit optical-clock memory.

Synthetic midday forcing and prescribed intercepted snow exercise the
interception/energy/radiation boundary. This is not a full land cold start.
"""
import argparse
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

import vegetated_land as ex
from gpu_ctsm.driver.vegetation_canopy import CanopyTraits,LeafEnvironment,prepare_vegetation_radiation
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.state.hydrology import CanopyWater
from gpu_ctsm.biogeophys.ground_albedo import cold_ground_albedo,soil_albedo_from_state,ground_albedo


def initial_conditions(snow=.05,*,ground_optics=False):
    record=jax.tree.map(lambda x:x[24],ex.records())
    t=jnp.asarray(270.);q=jnp.asarray(.002)
    record=record._replace(temperature=t,specific_humidity=q,longwave=jnp.asarray(300.),
        density=record.pressure/(287.04*t*(1.+.61*q)),
        potential_temperature=t*(100000./record.pressure)**(287.04/1004.64))
    traits=CanopyTraits(50.,83.5,1e6,1.5,.00963,2.43,2.525e-6,ex.RATES)
    env=LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,record.co2_partial_pressure,
        record.oxygen_partial_pressure,100.,.8,record.coszen,record.direct_shortwave,record.diffuse_shortwave)
    prepared=prepare_vegetation_radiation(ex.PLANTS,ex.DENSITY,ex.ALL,ex.CROWN,ex.AREA,.5,ex.WIDTHS,
        ex.OPTICS,traits,env,height_mode=3,leaf_mode=2)
    clock=cold_radiation_clock(prepared.radiation_geometry,ground=cold_ground_albedo() if ground_optics else None)
    land=ex.LAND._replace(land=ex.LAND.land._replace(canopy=CanopyWater(0.,jnp.asarray(snow))),
        auxiliary=ex.VegetationMemory(jnp.zeros_like(ex.DENSITY),jnp.asarray(0.)))
    return land,clock,record


def next_ground_optics(state,record):
    soil=soil_albedo_from_state(state.land.soil,ex.GRID,10)
    # These snow spectra are a prescribed RT boundary, not a SNICAR port.
    g=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),state.cover.albedo_fraction,
        resolved_snow=(state.land.snow.water>0.)&~state.unresolved_snow)
    return g._replace(valid=g.valid&soil.valid)


def run(records=2,snow=.05,*,ground_optics=False):
    land,clock,record=initial_conditions(snow,ground_optics=ground_optics)
    initial_land=land
    advance=jax.jit(lambda state,memory:ex.integrate_with_clock(
        state,ex.PLANTS,record,record,memory,ground_optics,
        next_ground=next_ground_optics if ground_optics else None,
        phase_change_model='clapp_hornberger' if ground_optics else None))
    water_net=0.;energy_net=0.
    print('Compiling and advancing cold records...',flush=True)
    for index in range(records):
        out=advance(land,clock)
        if not bool(out.committed):
            raise RuntimeError(f'cold record {index+1} did not commit: {out.interval}')
        step=out.interval
        water_net+=float(step.water_loss-step.water_input)
        energy_net+=float(step.energy_output-step.energy_input)
        land,clock=step.state,out.clock
        print(f'record {index+1}: accepted={int(step.accepted_steps)}, optical updates={int(clock.updates)}, '
              f'snow cover={float(land.auxiliary.snow_cover):.8f}, '
              f'canopy snow={float(land.land.canopy.snow):.8f} mm, '
              f'GPP={np.asarray(step.integrated_rates.gross)} kgC/individual',flush=True)
        if ground_optics:print('next mixed ground albedo:',np.asarray(clock.ground.direct),flush=True)
    water=ex.total_water(land.land)-ex.total_water(initial_land.land)+water_net
    heat=(ex.land_enthalpy(ex.GRID,land.land,ex.HYDRAULICS.porosity,ex.THERMAL)
        -ex.land_enthalpy(ex.GRID,initial_land.land,ex.HYDRAULICS.porosity,ex.THERMAL)+energy_net)/(records*1800.)
    np.testing.assert_allclose(water,0.,atol=1e-8)
    np.testing.assert_allclose(heat,0.,atol=1e-4)
    print('whole-trajectory water mm / mean energy W/m2:',float(water),float(heat),flush=True)
    print('last committed optical physical-valid flag:',bool(clock.response.physical_valid),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=int,default=2)
    parser.add_argument('--ground-optics',action='store_true',help='update soil-moisture ground optics each record')
    args=parser.parse_args()
    if args.records<1:parser.error('--records must be positive')
    run(args.records,ground_optics=args.ground_optics)
