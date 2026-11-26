"""Inspect actual BCI inputs and run one forcing record with a synthetic canopy.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/site_forcing.py

All missing experiment settings are explicit illustrative choices below.
This is an adapter demonstration, not historical ELM replay or a soil step.
"""
import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp

from canopy_energy import evaluate
from gpu_ctsm.biogeophys.leaf import saturation_specific_humidity
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_forcing
from gpu_ctsm.io import load_forcing,load_site_static,load_parameter_table,resample_forcing

ROOT=Path(__file__).resolve().parents[2]
POLICY=ForcingPolicy('UTC',0.,'circular_365',.5,.5,'constant',400.,400.,'zero')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'gpu_ctsm/data/reference')
    parser.add_argument('--month',default='2003-01')
    parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    source=load_forcing([args.data/'Climate_Forcing'/f'{args.month}.nc'])
    series=resample_forcing(source,1800,state_method='linear')
    prepared=prepare_forcing(series,POLICY)
    static=load_site_static(args.data/'SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc',
        args.data/'domain_1x1_Panama_ELM_c200422.nc')
    if abs(source.latitude-static.latitude)>1e-3 or abs(source.longitude-static.longitude)>1e-3:
        raise ValueError('forcing and surface/domain sites disagree')
    table=load_parameter_table(args.data/'Parameters_1000simulations_38parameter_values_corrected_header.csv')
    index=int(jnp.argmax(jnp.sum(prepared.fields.direct_shortwave+prepared.fields.diffuse_shortwave,axis=-1)))
    record=jax.tree_util.tree_map(lambda x:x[index],prepared.fields)
    ground_t=record.temperature
    ground_q=.95*saturation_specific_humidity(ground_t,record.pressure)[0]
    output=jax.jit(lambda forcing,tg,qg:evaluate(surface_layer=True,forcing=forcing,
        ground_temperature=tg,ground_humidity=qg,height_reference='host_offset'))(record,ground_t,ground_q)
    manifest=prepared.manifest|dict(surface=static.metadata,parameter_metadata=table.metadata,
        unresolved_parameters=list(table.unresolved),height_reference='host_offset',
        canopy='synthetic fixed canopy; no monthly-PFT or demographic initialization mapping',
        ground='prescribed T=air T, q=0.95*qsat(T); not an evolving soil calculation',
        sample_index=index,sample_time_seconds=float(record.time),
        sample_valid=bool(output.valid),discarded_night_shortwave_j_m2=float(jnp.sum(prepared.fields.discarded_shortwave)*1800.))
    print(f'{len(series.time)} half-hour records; {static.metadata["soil_layers"]} source soil layers; {table.values.shape[0]} parameter rows')
    print(f'example Tveg={float(output.energy.temperature):.5f} K, zeta={float(output.zeta):.6g}, valid={bool(output.valid)}')
    print('unresolved columns:',', '.join(table.unresolved))
    if args.manifest:
        args.manifest.parent.mkdir(parents=True,exist_ok=True)
        args.manifest.write_text(json.dumps(manifest,indent=2)+'\n')
        print(args.manifest)
    if not bool(output.valid):
        raise RuntimeError('Selected forcing/structure/soil assumptions did not converge')


if __name__=='__main__':main()
