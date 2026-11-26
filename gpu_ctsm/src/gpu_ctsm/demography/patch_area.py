"""Native patch-area precision correction and source patch numbering."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .canopy_transfer import _ordered_sum
from ..biogeochem.litter import litter_total


def patch_numbers(patches):
    """set_patchno: oldest non-bare=1; nocomp label zero always receives zero."""
    capacity=patches.active.size
    def assign(carry,i):
        values,number=carry
        active=patches.active[i];bare=patches.nocomp_label[i]==0
        value=jnp.where(bare,0,number)
        return (values.at[i].set(jnp.where(active,value,-1)),number+(active&~bare).astype(jnp.int32)),None
    (values,_),_=jax.lax.scan(assign,(jnp.full(capacity,-1,jnp.int32),jnp.array(1,jnp.int32)),
        jnp.arange(capacity-1,-1,-1,dtype=jnp.int32))
    return values


class PatchAreaCheck(NamedTuple):
    patches: object
    largest: object
    delta: object  # source area_site - sum(area), m2
    resize_error: object  # increment for native C12 patch_resize_err, kgC; excludes live plants
    adjusted: object
    valid: object


def check_patch_area(initial,site_area):
    """Original check_patch_area: fail >1e-6 m2, fix >nearzero roundoff.

    Sum and largest-tie selection follow oldest-to-youngest order. Only the
    largest patch's area changes. Absolute cohort numbers/per-plant pools and
    per-area litter/seed concentrations stay unchanged; the induced carbon
    gain/loss is returned as the exact source numerical resize receipt.
    """
    if jnp.ndim(site_area)!=0 or initial.active.ndim!=1:
        raise ValueError('pointwise site area and explicit patch axis required')
    m=initial.active;capacity=m.size
    area=jnp.where(m,initial.area,0.)
    total=_ordered_sum(area[::-1]);delta=site_area-total
    indices=jnp.arange(capacity,dtype=jnp.int32)
    largest=jnp.max(jnp.where(m&(area==jnp.max(area)),indices,-1))
    at=jnp.maximum(largest,0)
    point=jax.tree.map(lambda x:x[at],initial)
    seed_stock=point.area*(jnp.sum(point.litter.seeds.viable)+jnp.sum(point.litter.seeds.germinated))
    litter_stock=point.area*litter_total(point.litter.pools)
    # Preserve PatchMassStock's rounded absolute masses and the subsequent
    # source multiply/divide, rather than algebraically canceling old area.
    seed_stock,litter_stock=jax.lax.optimization_barrier((seed_stock,litter_stock))
    absolute=jax.lax.optimization_barrier(seed_stock+litter_stock)
    product=jax.lax.optimization_barrier(absolute*delta)
    change=jnp.abs(delta)>1e-30
    error=jnp.where(change,product/jnp.where(point.area>0.,point.area,1.),0.)
    proposed=initial._replace(area=initial.area.at[at].add(jnp.where(change,delta,0.)))
    valid=(jnp.ndim(site_area)==0)&jnp.isfinite(site_area)&(site_area>0.)&(largest>=0)
    valid=valid&jnp.all(jnp.where(m,jnp.isfinite(initial.area)&(initial.area>0.),True))
    valid=valid&jnp.isfinite(delta)&(jnp.abs(delta)<=1e-6)&jnp.isfinite(error)&(proposed.area[at]>0.)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,initial)
    return PatchAreaCheck(selected,jnp.where(valid,largest,-1),delta,jnp.where(valid,error,0.),valid&change,valid)
