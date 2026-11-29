"""Selected split-mineral-N SoilBiogeochemNLeaching and state update."""
from typing import NamedTuple
import jax
import jax.numpy as jnp

# Source default-real literal, promoted to r8 (not exactly Python 0.05).
RUNOFF_MIXING_DEPTH=0.05000000074505806


class NitrateLeaching(NamedTuple):
    nitrate: jax.Array  # gN/m3, source state update including max(.,0)
    drainage: jax.Array  # gN/m3/s
    runoff: jax.Array
    total_water: jax.Array  # kg/m2, all physical soil layers
    surface_water: jax.Array
    drainage_export: jax.Array  # gN/m2 per step
    runoff_export: jax.Array
    numerical_import: jax.Array  # gN/m2 from source max(.,0)
    residual: jax.Array
    valid: jax.Array


def nitrate_leaching(nitrate,liquid,interfaces,thickness,drainage,surface_runoff,
        soluble_fraction,timestep,*,movement_leaching=None,allow_mineral_roundoff=False):
    """Pointwise column; vmap columns. Physical soil may extend below BGC.

    Default is use_nitrif_denitrif=True, use_nvmovement=False. Supplying
    movement_leaching selects the source precomputed-movement flux branch;
    nitrate must then be the movement module's restored pre-leaching state.
    This routine does not produce that optional movement state/flux.
    allow_mineral_roundoff admits nitrate strictly greater than -1e-12 for
    the enclosing source precision transaction; the source max update records
    its numerical import. It never authorizes larger negative inputs.
    Entirely dry columns reproduce undefined source denominators as invalid
    proposals. With a dry surface mixing layer and zero surface runoff,
    surface nitrate export is zero and subsurface leaching can still proceed.
    """
    nitrate=jnp.asarray(nitrate);liquid=jnp.asarray(liquid)
    edges=jnp.asarray(interfaces);dz=jnp.asarray(thickness)
    if nitrate.ndim!=1 or liquid.ndim!=1 or dz.shape!=liquid.shape or edges.shape!=(liquid.size+1,) or nitrate.size>liquid.size:
        raise ValueError('explicit physical soil grid and leading decomposition layers required')
    n=nitrate.size;dt=jnp.asarray(timestep);sf=jnp.asarray(soluble_fraction)
    # Source adds layers serially. Use scan rather than reassociating totals.
    total=jax.lax.scan(lambda carry,x:(carry+x,None),jnp.array(0.,liquid.dtype),liquid)[0]
    fraction=jnp.where(edges[1:]<=RUNOFF_MIXING_DEPTH,1.,
        jnp.where(edges[:-1]<RUNOFF_MIXING_DEPTH,(RUNOFF_MIXING_DEPTH-edges[:-1])/dz,0.))
    surface=jax.lax.scan(lambda carry,x:(carry+x,None),jnp.array(0.,liquid.dtype),liquid*fraction)[0]
    wet=liquid[:n]>0.
    concentration=jnp.where(wet,sf*nitrate*dz[:n]/jnp.where(wet,liquid[:n],1.),0.)
    if movement_leaching is None:
        initial=concentration*drainage*liquid[:n]/(total*dz[:n])
        initial=jnp.maximum(jnp.minimum(initial,nitrate/dt),0.)
    else:
        initial=jnp.asarray(movement_leaching)
        if initial.shape!=nitrate.shape:raise ValueError('movement leaching must match nitrate layers')
    # In the partial layer the source fraction cancels with the shallow
    # depth denominator; do not multiply by fraction a second time.
    no_surface_export = (surface == 0.) & (surface_runoff == 0.)
    mixing_water = jnp.where(no_surface_export, 1., surface)
    runoff=jnp.where(fraction[:n]>0.,concentration*surface_runoff*liquid[:n]/(mixing_water*dz[:n]),0.)
    runoff=jnp.maximum(jnp.minimum(runoff,nitrate/dt-initial),0.)
    loss=initial if movement_leaching is not None else jnp.maximum(jnp.minimum(initial,sf*nitrate/dt),0.)
    raw=nitrate-(loss+runoff)*dt;new=jnp.maximum(raw,0.)
    numerical=jnp.sum((new-raw)*dz[:n])
    export=jnp.sum(loss*dz[:n])*dt;runoff_export=jnp.sum(runoff*dz[:n])*dt
    residual=jnp.sum((new-nitrate)*dz[:n])+export+runoff_export-numerical
    input_positive=(nitrate>-1e-12) if allow_mineral_roundoff else (nitrate>=0.)
    valid=(jnp.all(jnp.isfinite(nitrate)&input_positive)&jnp.all(jnp.isfinite(liquid)&(liquid>=0.))
        &jnp.all(jnp.isfinite(dz)&(dz>0.))&jnp.all(jnp.isfinite(edges))&(edges[0]==0.)
        &jnp.all(jnp.abs(jnp.diff(edges)-dz)<1e-12)&(total>0.)&((surface>0.)|no_surface_export)
        &jnp.isfinite(dt)&(dt>0.)&jnp.isfinite(sf)&(sf>=0.)&(sf<=1.)
        &jnp.isfinite(drainage)&jnp.isfinite(surface_runoff)&jnp.all(jnp.isfinite(loss)&(loss>=0.))
        &jnp.all(jnp.isfinite(runoff))&jnp.all(jnp.isfinite(new))&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return NitrateLeaching(new,loss,runoff,total,surface,export,runoff_export,numerical,residual,valid)
