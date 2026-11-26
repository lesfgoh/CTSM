"""Capture native ESMF site weights and original raw stream stencil for tests."""
import hashlib,json
from pathlib import Path
import numpy as np
import xarray as xr
ROOT=Path(__file__).resolve().parents[2]


def main():
    data=ROOT/'gpu_ctsm/data';mapped=json.loads((data/'generated/methane_tws/site_tws_coefficients.json').read_text())
    parameters=data/'reference/ctsm_defaults/finundated_inversiondata_0.9x1.25_c170706.nc'
    with xr.open_dataset(parameters,decode_times=False,mask_and_scale=False) as d:
        indices=np.array(mapped['source_indices'])-1
        stencil={k:np.asarray(d[k]).reshape(-1)[indices].tolist() for k in ['FWS_TWS_A','FWS_TWS_B','LATIXY','LONGXY']}
    output=dict(scope='Original raw four-point TWS stencil with native ESMF bilinear weights for reconstructed BCI site',
        latitude=mapped['latitude'],longitude=mapped['longitude'],source_indices=mapped['source_indices'],weights=mapped['weights'],
        slope=mapped['slope'],intercept=mapped['intercept'],stencil=stencil,esmf_version=mapped['esmf_version'],
        source_urls=mapped['source_urls'],source_sha256={Path(k).name:v for k,v in mapped['provenance']['files'].items()})
    path=ROOT/'gpu_ctsm/fixtures/methane_tws_mapping_reference.json';path.write_text(json.dumps(output,indent=2)+'\n');print(path)


if __name__=='__main__':main()
