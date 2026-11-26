"""Raw malformed-CF stream metadata and native ESMF sparse stencil mapping."""
import json
from pathlib import Path
import numpy as np
import pytest
from netCDF4 import Dataset
from gpu_ctsm.io.methane import read_mapped_tws
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_tws_mapping_reference.json').read_text())


def files(tmp_path):
    r=REFERENCE;stencil=r['stencil'];param=tmp_path/'parameters.nc';mesh=tmp_path/'mesh.nc';weights=tmp_path/'weights.nc'
    with Dataset(param,'w') as d:
        for key,size in [('time',1),('lsmlat',2),('lsmlon',2)]:d.createDimension(key,size)
        for key in ['FWS_TWS_A','FWS_TWS_B']:
            v=d.createVariable(key,'f8',('time','lsmlat','lsmlon'));v[:]=np.array(stencil[key]).reshape(1,2,2)
            v.setncattr('scale_factor' if key.endswith('A') else 'add_offset','TWS')
        for key in ['LATIXY','LONGXY']:d.createVariable(key,'f8',('lsmlat','lsmlon'))[:]=np.array(stencil[key]).reshape(2,2)
    with Dataset(mesh,'w') as d:
        d.createDimension('elementCount',4);d.createDimension('coordDim',2)
        d.createVariable('centerCoords','f8',('elementCount','coordDim'))[:]=np.column_stack((stencil['LONGXY'],stencil['LATIXY']))
        d.createVariable('elementMask','i4',('elementCount',))[:]=1
    with Dataset(weights,'w') as d:
        for key,size in [('n_a',4),('n_b',1),('n_s',4)]:d.createDimension(key,size)
        d.ESMF_regrid_method='Bilinear'
        d.createVariable('xc_a','f8',('n_a',))[:]=stencil['LONGXY']
        for key,values,dtype,dim in [('row',[1]*4,'i4','n_s'),('col',[1,2,3,4],'i4','n_s'),('S',r['weights'],'f8','n_s'),
            ('xc_b',[r['longitude']],'f8','n_b'),('yc_b',[r['latitude']],'f8','n_b')]:d.createVariable(key,dtype,(dim,))[:]=values
    return param,mesh,weights


def test_original_native_stencil_and_descriptive_scale_offset_attributes(tmp_path):
    paths=files(tmp_path);r=REFERENCE
    mapped=read_mapped_tws(*paths,latitude=r['latitude'],longitude=r['longitude']-360.)
    np.testing.assert_allclose([mapped.slope,mapped.intercept],[r['slope'],r['intercept']],rtol=1e-14)
    assert mapped.slope<0.
    assert mapped.provenance['parameter_attributes']['FWS_TWS_A']['scale_factor']=='TWS'
    assert len(mapped.provenance['files'])==3


@pytest.mark.parametrize('failure',['source_order','mask','weight','unmapped','target'])
def test_no_silent_mapping_or_decoding_fallback(tmp_path,failure):
    p,m,w=files(tmp_path)
    if failure=='source_order':
        with Dataset(m,'a') as d:d['centerCoords'][0,0]+=.1
    if failure=='mask':
        with Dataset(m,'a') as d:d['elementMask'][0]=0
    if failure=='weight':
        with Dataset(w,'a') as d:d['S'][:]=.1
    if failure=='unmapped':
        with Dataset(w,'a') as d:d['row'][:]=2
    with pytest.raises(ValueError):read_mapped_tws(p,m,w,latitude=REFERENCE['latitude']+(1. if failure=='target' else 0.))
