"""Complete selected C12 FuseLitter pools and pending source flux receipts."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.litter import FragmentingLitter
from .seeds import DefaultSeedBank
from ..biogeochem.litter import litter_total,litter_valid


class PatchLitter(NamedTuple):
    pools: FragmentingLitter
    incoming: FragmentingLitter
    fragmented: FragmentingLitter
    seeds: DefaultSeedBank  # here each member is PFT, with no extra patch axis
    seed_local: object
    seed_external: object
    seed_decay: DefaultSeedBank
    germination: object


class PatchLitterFusion(NamedTuple):
    state: PatchLitter
    carbon_residual: object  # absolute kgC, stocks only
    receipt_residual: object  # max absolute area-integral residual over all fields
    valid: object


def _layout(state):
    p=state.pools
    if p.above_wood.shape!=(4,) or p.leaf.shape!=(3,) or p.below_wood.ndim!=2 or p.below_wood.shape[0]!=4:
        raise ValueError('one patch with explicit four fuel/three chemistry axes required')
    layers=p.below_wood.shape[1]
    if layers<1 or p.root.shape!=(3,layers):raise ValueError('matching explicit soil-layer axes required')
    for group in (state.incoming,state.fragmented):
        if jax.tree.structure(group)!=jax.tree.structure(p) or any(a.shape!=b.shape for a,b in zip(group,p)):
            raise ValueError('preserve complete source litter stocks/input/fragmentation layouts')
    shape=state.seeds.viable.shape
    if len(shape)!=1 or shape[0]<1:raise ValueError('one patch with explicit one-dimensional PFT seed axis required')
    for value in (*state.seeds,state.seed_local,state.seed_external,*state.seed_decay,state.germination):
        if value.shape!=shape:raise ValueError('matching source PFT seed/flux axes required')


def patch_litter_valid(state):
    _layout(state)
    valid=litter_valid(state.pools)
    for value in jax.tree.leaves(state):valid=valid&jnp.all(jnp.isfinite(value))
    for value in state.seeds:valid=valid&jnp.all(value>=0.)
    return valid


def fuse_patch_litter(recipient,donor,recipient_area,donor_area):
    """Original FuseLitter self weight and complement, including every receipt.

    Stocks and all current incoming/fragmented/seed flux fields are area
    normalized. Cohort numbers are absolute and do not use this weighting.
    Signed finite flux receipts are retained. Failed physical/budget checks
    restore the complete recipient, including its pending fluxes.
    """
    _layout(recipient);_layout(donor)
    if jax.tree.structure(recipient)!=jax.tree.structure(donor) or any(a.shape!=b.shape for a,b in
            zip(jax.tree.leaves(recipient),jax.tree.leaves(donor))):
        raise ValueError('preserve complete donor/recipient litter capacity')
    if jnp.ndim(recipient_area)!=0 or jnp.ndim(donor_area)!=0:raise ValueError('pointwise patch areas required')
    total=recipient_area+donor_area
    weight=recipient_area/jnp.where(total>0.,total,1.)
    proposal=jax.tree.map(lambda a,b:a*weight+b*(1.-weight),recipient,donor)
    carbon=lambda s:litter_total(s.pools)+jnp.sum(s.seeds.viable+s.seeds.germinated)
    residual=carbon(proposal)*total-carbon(recipient)*recipient_area-carbon(donor)*donor_area
    maximum=jnp.array(0.,dtype=jnp.result_type(recipient_area,donor_area,1.));good=jnp.array(True)
    for new,a,b in zip(jax.tree.leaves(proposal),jax.tree.leaves(recipient),jax.tree.leaves(donor)):
        error=new*total-a*recipient_area-b*donor_area
        maximum=jnp.maximum(maximum,jnp.max(jnp.abs(error)))
        scale=jnp.maximum(1.,jnp.abs(a*recipient_area)+jnp.abs(b*donor_area))
        good=good&jnp.all(jnp.isfinite(error)&(jnp.abs(error)<=1e-12*scale))
    valid=(patch_litter_valid(recipient)&patch_litter_valid(donor)&patch_litter_valid(proposal)
        &jnp.isfinite(recipient_area)&(recipient_area>0.)&jnp.isfinite(donor_area)&(donor_area>0.)&good
        &jnp.isfinite(residual)&(jnp.abs(residual)<=1e-12*jnp.maximum(1.,jnp.abs(carbon(recipient)*recipient_area)+jnp.abs(carbon(donor)*donor_area))))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,recipient)
    return PatchLitterFusion(selected,residual,maximum,valid)
