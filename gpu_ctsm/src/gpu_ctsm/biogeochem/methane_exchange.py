"""Source soil ebullition and patch aerenchyma proposals, before gas transport."""
from typing import NamedTuple
import jax
import jax.numpy as jnp

RGAS_MOLAR=(6.02214e26*1.38065e-23)/1000.
GRAVITY=9.80616


def _henry(temperature,coefficient,theta):
    inverse=jnp.exp(-coefficient*(1./temperature-1./298.)+jnp.log(theta))
    return temperature/inverse*.0821


class MethaneEbullition(NamedTuple):
    rate: jax.Array  # mol CH4/m3 soil/s, demand only; can exceed available stock/dt
    pressure: jax.Array  # atmospheric + hydrostatic, Pa
    saturation_ratio: jax.Array
    valid: jax.Array


def methane_ebullition(methane,temperature,porosity,nodes,interfaces,water_table_layer,
        atmospheric_pressure,surface_water,surface_fraction,maximum_saturation,timestep,*,saturated=False):
    """Non-lake ch4_ebul. Transport releases bubbles at the water table.

    Threshold is vgc_max * 0.57; removal is (vgc-threshold)*concentration/dt,
    exactly as source, not an excess-concentration formula or a stock cap.
    Saturated columns add ponding pressure where surface_fraction > 0.
    """
    c,t,phi,z=jnp.broadcast_arrays(*(jnp.asarray(x) for x in (methane,temperature,porosity,nodes)))
    if c.ndim<1 or jnp.shape(interfaces)[-1:]!=(c.shape[-1]+1,):raise ValueError('physical layer nodes and all interfaces required')
    edges=jnp.asarray(interfaces);jwt=jnp.broadcast_to(jnp.asarray(water_table_layer),c.shape[:-1]);dt=jnp.asarray(timestep)
    # take_along_axis supports both a shared grid and explicit column grids.
    edges=jnp.broadcast_to(edges,c.shape[:-1]+(c.shape[-1]+1,))
    table=jnp.take_along_axis(edges,jnp.clip(jwt,0,c.shape[-1]).astype(jnp.int32)[...,None],axis=-1)[...,0]
    pressure=jnp.asarray(atmospheric_pressure)[...,None]+1000.*GRAVITY*(z-table[...,None])
    fraction=jnp.asarray(surface_fraction)
    if saturated:
        pressure=pressure+jnp.where(fraction>0.,1000.*GRAVITY*jnp.asarray(surface_water)/1000.
            /jnp.where(fraction>0.,fraction,1.),0.)[...,None]
    ratio=c/phi/_henry(t,1600.,714.29)*RGAS_MOLAR*t/pressure
    active=(jnp.arange(c.shape[-1])+1>jwt[...,None])&(t>273.15)
    rate=jnp.where(active&(ratio>jnp.asarray(maximum_saturation)[...,None]*.57),
        (ratio-jnp.asarray(maximum_saturation)[...,None]*.57)*c/dt[...,None],0.)
    valid=jnp.all(jnp.isfinite(c)&(c>=0.)&jnp.isfinite(t)&(t>0.)&jnp.isfinite(phi)&(phi>0.)&(phi<=1.)
        &jnp.isfinite(z)&(z>edges[...,:-1])&(z<edges[...,1:])&jnp.isfinite(pressure)&(pressure>0.)
        &jnp.isfinite(ratio)&jnp.isfinite(rate)&(rate>=0.),axis=-1)
    valid=valid&jnp.all(jnp.isfinite(edges)&(edges>=0.),axis=-1)&(edges[...,0]==0.)&jnp.all(jnp.diff(edges)>0.,axis=-1)
    valid=valid&jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=c.shape[-1])&jnp.isfinite(dt)&(dt>0.)
    valid=valid&jnp.isfinite(atmospheric_pressure)&(jnp.asarray(atmospheric_pressure)>0.)
    valid=valid&jnp.isfinite(surface_water)&(jnp.asarray(surface_water)>=0.)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
    valid=valid&jnp.isfinite(maximum_saturation)&(jnp.asarray(maximum_saturation)>=0.)&(jnp.asarray(maximum_saturation)<=1.)
    return MethaneEbullition(rate,pressure,ratio,valid)


class AerenchymaParameters(NamedTuple):
    unsaturated_ratio: jax.Array
    minimum_porosity: jax.Array
    area_scale: jax.Array
    path_resistance: jax.Array  # source rob


class AerenchymaForcing(NamedTuple):
    porosity: jax.Array  # physical layer
    water_volume: jax.Array
    temperature: jax.Array
    methane: jax.Array
    oxygen: jax.Array
    effective_roots: jax.Array  # rootr: transpiration weighting
    root_fraction: jax.Array  # rootfr: diffusion weighting (distinct!)
    nodes: jax.Array
    thickness: jax.Array
    transpiration: jax.Array  # mm/s, negative source outflow clipped to zero
    annual_npp: jax.Array  # gC/m2/year, negative source NPP clipped to zero
    ground_conductance: jax.Array  # m/s
    atmospheric_methane: jax.Array  # mol/m3 air
    atmospheric_oxygen: jax.Array
    tiller_porosity: jax.Array  # initial local scalar, mutated sequentially in source
    aboveground_npp: object = None  # annual-average gC/m2/s; None = source missing
    belowground_npp: object = None


class AerenchymaPotential(NamedTuple):
    transpiration: jax.Array  # mol CH4/m3 soil/s
    diffusion: jax.Array  # mol CH4/m3 soil/s
    oxygen_import: jax.Array  # mol O2/m3 soil/s
    porosity_history: jax.Array  # source sequential local porosity
    final_tiller_porosity: jax.Array  # receipt; not a persistent checkpoint field
    valid: jax.Array


def aerenchyma_potential(forcing,parameters,water_table_layer,*,vegetated=True,saturated=False,
        transpiration_loss=True,prognostic_oxidation=True):
    """SiteOxAere with source sequential poros_tiller mutation intact.

    Pointwise patch; vmap patches/columns. Source changes tiller porosity ONLY
    in warm vegetated layers below jwt. Unsaturated scaling compounds on
    each eligible layer before the minimum floor. It is reset by the caller
    for each patch/call. Neither rootfr nor rootr is silently normalized.
    """
    f=forcing;p=parameters;t=jnp.asarray(f.temperature);n=t.size
    if t.ndim!=1:raise ValueError('pointwise physical layer vector required; vmap patches')
    arrays=(f.porosity,f.water_volume,f.methane,f.oxygen,f.effective_roots,f.root_fraction,f.nodes,f.thickness)
    if any(jnp.shape(x)!=(n,) for x in arrays):raise ValueError('explicit patch and physical layer mapping required')
    phi=jnp.asarray(f.porosity);water=jnp.minimum(phi,jnp.asarray(f.water_volume))
    henry=_henry(t,1600.,714.29)
    dissolved=jnp.asarray(f.methane)/((phi-water)/henry+water)
    tran=jnp.maximum(dissolved*jnp.asarray(f.effective_roots)*f.transpiration/jnp.asarray(f.thickness)/1000.,0.)
    tran=jnp.where(jnp.asarray(vegetated)&jnp.asarray(transpiration_loss),tran,0.)
    ratio=jnp.array(.5,dtype=t.dtype)
    if f.aboveground_npp is not None and f.belowground_npp is not None:
        ag=jnp.asarray(f.aboveground_npp);bg=jnp.asarray(f.belowground_npp)
        ratio=jnp.where((ag>0.)&(bg>0.),bg/jnp.where(ag+bg!=0.,ag+bg,1.),.5)
    tillers=jnp.maximum(f.annual_npp,0.)*ratio*4./.22
    active=(jnp.arange(n)+1>water_table_layer)&(t>273.15)&jnp.asarray(vegetated)
    def update(old,enabled):
        value=old if saturated else old*p.unsaturated_ratio
        new=jnp.where(enabled,jnp.maximum(value,p.minimum_porosity),old)
        return new,new
    final,history=jax.lax.scan(update,jnp.asarray(f.tiller_porosity,dtype=t.dtype),active)
    area=p.area_scale*tillers*history*jnp.pi*2.9e-3**2.
    def conductance(diffusivity):
        root=area*jnp.asarray(f.root_fraction)*diffusivity/(jnp.asarray(f.nodes)*p.path_resistance)
        return 1./(1./(root+1e-12)+1./(f.ground_conductance+1e-12))
    aere=jnp.maximum(conductance(.1875*1e-4)*(jnp.asarray(f.methane)/phi/henry-f.atmospheric_methane)
        /jnp.asarray(f.thickness),0.)
    oxygen=jnp.maximum(-conductance((.1875*1e-4)*.1759/.1875)*(jnp.asarray(f.oxygen)/phi/_henry(t,1500.,769.23)
        -f.atmospheric_oxygen)/jnp.asarray(f.thickness),0.)
    aere=jnp.where(active,aere,0.);oxygen=jnp.where(active&jnp.asarray(prognostic_oxidation),oxygen,0.)
    valid=jnp.array(True)
    for x in arrays:valid=valid&jnp.all(jnp.isfinite(x))
    valid=valid&jnp.all(jnp.isfinite(t)&(t>0.)&(phi>0.)&(phi<=1.)&(jnp.asarray(f.water_volume)>=0.)
        &(jnp.asarray(f.methane)>=0.)&(jnp.asarray(f.oxygen)>=0.)&(jnp.asarray(f.effective_roots)>=0.)
        &(jnp.asarray(f.root_fraction)>=0.)&(jnp.asarray(f.nodes)>0.)&(jnp.asarray(f.thickness)>0.))
    for x in (f.ground_conductance,f.atmospheric_methane,f.atmospheric_oxygen,f.tiller_porosity,p.area_scale):
        valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)
    valid=valid&jnp.isfinite(f.transpiration)&jnp.isfinite(f.annual_npp)
    valid=valid&jnp.isfinite(p.path_resistance)&(jnp.asarray(p.path_resistance)>0.)
    for x in (p.unsaturated_ratio,p.minimum_porosity):valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)&(jnp.asarray(x)<=1.)
    jwt=jnp.asarray(water_table_layer)
    valid=valid&jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=n)
    for x in (f.aboveground_npp,f.belowground_npp):
        if x is not None:valid=valid&jnp.isfinite(x)
    for x in (tran,aere,oxygen):valid=valid&jnp.all(jnp.isfinite(x)&(x>=0.))
    return AerenchymaPotential(tran,aere,oxygen,history,final,valid)


class AerenchymaColumn(NamedTuple):
    methane: jax.Array  # includes transpiration; do not export it twice
    transpiration: jax.Array  # subset diagnostic
    oxygen_import: jax.Array
    patch_methane: jax.Array  # capped before patch-area weighting
    valid: jax.Array


def aerenchyma_column(methane,production,potentials,patch_weights,timestep):
    """Source patch cap then serial column accumulation, complete patch set."""
    c=jnp.asarray(methane);weights=jnp.asarray(patch_weights);dt=jnp.asarray(timestep)
    if c.ndim!=1 or weights.ndim!=1 or jnp.shape(production)!=c.shape or potentials.diffusion.shape!=(weights.size,c.size):
        raise ValueError('complete patch by physical-layer mapping required')
    cap=jnp.minimum(potentials.diffusion+potentials.transpiration,c/dt+jnp.asarray(production))
    values=(cap*weights[:,None],jnp.minimum(potentials.transpiration,cap)*weights[:,None],potentials.oxygen_import*weights[:,None])
    def total(x):return jax.lax.scan(lambda carry,value:(carry+value,None),jnp.zeros_like(c),x)[0]
    valid=(jnp.all(potentials.valid)&jnp.all(jnp.isfinite(weights)&(weights>=0.))&(jnp.abs(jnp.sum(weights)-1.)<1e-12)
        &jnp.all(jnp.isfinite(c)&(c>=0.))&jnp.all(jnp.isfinite(production)&(jnp.asarray(production)>=0.))&jnp.isfinite(dt)&(dt>0.))
    return AerenchymaColumn(*(total(x) for x in values),cap,valid)


def fates_tiller_porosity(woody_fraction,nongrass_ratio):
    """Exact FATES branch blend in ch4_aere; caller validates fraction/ratio."""
    return jnp.asarray(woody_fraction)*.3+(1.-jnp.asarray(woody_fraction))*.3*jnp.asarray(nongrass_ratio)
