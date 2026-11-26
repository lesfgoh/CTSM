"""Host-only TWS stream coefficient mapping using native ESMF sparse weights."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import xarray as xr


@dataclass(frozen=True)
class MappedTWS:
    slope: float
    intercept: float
    longitude: float
    latitude: float
    source_indices: np.ndarray  # original one-based ESMF columns
    weights: np.ndarray
    provenance: dict


def read_mapped_tws(parameters,source_mesh,weight_file,*,destination=1,latitude=None,longitude=None):
    """Read raw FWS_TWS_A/B and apply existing native bilinear weights.

    The pinned parameter file uses nonnumeric scale_factor='TWS' and
    add_offset='TWS' attributes. These are descriptions, not CF transforms.
    Use raw numeric arrays; never let automatic CF decoding interpret them.
    Source mesh/data center ordering is verified before sparse application.
    No nearest-neighbor, planar bilinear or unmapped-point fallback is used.
    """
    paths=[Path(p) for p in (parameters,source_mesh,weight_file)]
    with xr.open_dataset(paths[0],decode_times=False,mask_and_scale=False) as ds:
        a=np.asarray(ds['FWS_TWS_A'].isel(time=0).transpose('lsmlat','lsmlon'),dtype=float).ravel()
        b=np.asarray(ds['FWS_TWS_B'].isel(time=0).transpose('lsmlat','lsmlon'),dtype=float).ravel()
        lon=np.asarray(ds['LONGXY'].transpose('lsmlat','lsmlon'),dtype=float).ravel()
        lat=np.asarray(ds['LATIXY'].transpose('lsmlat','lsmlon'),dtype=float).ravel()
        metadata={k:dict(ds[k].attrs) for k in ['FWS_TWS_A','FWS_TWS_B']}
    with xr.open_dataset(paths[1],decode_times=False,mask_and_scale=False) as mesh:
        centers=np.asarray(mesh['centerCoords'],dtype=float)
        mask=np.asarray(mesh['elementMask'])
    if centers.shape!=(a.size,2) or a.shape!=b.shape or lon.shape!=a.shape or lat.shape!=a.shape:
        raise ValueError('parameter/mesh source capacities differ')
    if not np.all(np.isfinite(centers)) or not np.allclose(centers[:,1],lat,rtol=0.,atol=1e-8) or not np.all(np.abs((centers[:,0]-lon+180.)%360.-180.)<1e-8):
        raise ValueError('parameter/mesh source center order differs')
    with xr.open_dataset(paths[2],decode_times=False,mask_and_scale=False) as w:
        if str(w.attrs.get('ESMF_regrid_method','')).lower()!='bilinear':raise ValueError('native ESMF bilinear weight file required')
        if w.sizes.get('n_a')!=a.size or not 1<=destination<=w.sizes.get('n_b',0):raise ValueError('weight source/destination capacity differs')
        select=np.asarray(w['row'])==destination
        indices=np.asarray(w['col'])[select].astype(np.int64)
        values=np.asarray(w['S'],dtype=float)[select]
        target_lon=float(w['xc_b'][destination-1]);target_lat=float(w['yc_b'][destination-1])
        weight_metadata=dict(w.attrs)
    if indices.size==0 or np.any(indices<1) or np.any(indices>a.size):raise ValueError('unmapped or invalid sparse source indices')
    if values.ndim!=1 or not np.all(np.isfinite(values)) or np.any(values<-1e-12) or abs(values.sum()-1.)>1e-10:
        raise ValueError('invalid/non-normalized native bilinear weights')
    if latitude is not None and abs(target_lat-latitude)>1e-8:raise ValueError('destination latitude differs')
    if longitude is not None and abs((target_lon-longitude+180.)%360.-180.)>1e-8:raise ValueError('destination longitude differs')
    selected=indices-1
    if np.any(mask[selected]!=1) or not np.all(np.isfinite(a[selected])) or not np.all(np.isfinite(b[selected])):
        raise ValueError('mapped source point masked or nonfinite')
    for key,values_in in [('FWS_TWS_A',a[selected]),('FWS_TWS_B',b[selected])]:
        for attribute in ('_FillValue','missing_value'):
            if attribute in metadata[key] and np.any(np.isin(values_in,np.atleast_1d(metadata[key][attribute]))):
                raise ValueError('mapped coefficient contains a source missing-value marker')
    provenance=dict(files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        destination_index=destination,parameter_attributes=metadata,weight_attributes=weight_metadata,
        decoding='raw numeric arrays; descriptive text scale/offset attributes ignored',
        method='native ESMF bilinear center-to-center sparse weights; no fallback')
    return MappedTWS(float(np.dot(values,a[selected])),float(np.dot(values,b[selected])),target_lon,target_lat,
        indices,values,provenance)
