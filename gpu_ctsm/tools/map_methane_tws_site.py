"""Generate native ESMF site weights and provenance for the pinned TWS stream."""
import argparse,json,subprocess
from pathlib import Path
from netCDF4 import Dataset
from gpu_ctsm.io.methane import read_mapped_tws


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters',type=Path,required=True);parser.add_argument('--source-mesh',type=Path,required=True)
    parser.add_argument('--site-manifest',type=Path,required=True);parser.add_argument('--esmf',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    site=json.loads(args.site_manifest.read_text());lat=site['latitude'];lon=site['longitude']%360.
    destination=out/'site_mesh.nc';weights=out/'weights.nc'
    # Bilinear destination uses the center. A small regional quad supplies
    # mesh topology; its artificial corners are not source-data assumptions.
    with Dataset(destination,'w',format='NETCDF4') as d:
        d.gridType='unstructured mesh';d.version='0.9'
        for key,size in [('nodeCount',4),('elementCount',1),('coordDim',2),('maxNodePElement',4)]:d.createDimension(key,size)
        v=d.createVariable('nodeCoords','f8',('nodeCount','coordDim'));v.units='degrees'
        v[:]=[[lon-.01,lat-.01],[lon+.01,lat-.01],[lon+.01,lat+.01],[lon-.01,lat+.01]]
        v=d.createVariable('elementConn','i4',('elementCount','maxNodePElement'),fill_value=-1);v[:]=[[1,2,3,4]]
        d.createVariable('numElementConn','i4',('elementCount',))[:]=4
        v=d.createVariable('centerCoords','f8',('elementCount','coordDim'));v.units='degrees';v[:]=[[lon,lat]]
        d.createVariable('elementMask','i4',('elementCount',))[:]=1
    command=[str(args.esmf.resolve()),'--source',str(args.source_mesh.resolve()),'--destination',str(destination),
        '--weight',str(weights),'--method','bilinear','--src_type','ESMFMESH','--dst_type','ESMFMESH',
        '--src_loc','center','--dst_loc','center','--dst_regional','--no_log']
    # Existing weights are an output of this reproducible invocation.
    if weights.exists():weights.unlink()
    subprocess.run(command,cwd=out,check=True)
    mapped=read_mapped_tws(args.parameters,args.source_mesh,weights,latitude=lat,longitude=lon)
    result=dict(slope=mapped.slope,intercept=mapped.intercept,latitude=mapped.latitude,longitude=mapped.longitude,
        source_indices=mapped.source_indices.tolist(),weights=mapped.weights.tolist(),provenance=mapped.provenance,
        esmf_version=subprocess.check_output([str(args.esmf.resolve()),'-V'],cwd=out,text=True).strip(),command=command,
        source_urls=['https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/lnd/clm2/paramdata/'+p.name for p in (args.parameters,args.source_mesh)],
        scope='Pinned-default CTSM reconstruction; original Dr Cheng stream/configuration not archived')
    (out/'site_tws_coefficients.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['slope','intercept','latitude','longitude','esmf_version']},indent=2))


if __name__=='__main__':main()
