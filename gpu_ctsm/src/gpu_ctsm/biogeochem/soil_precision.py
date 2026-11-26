"""Source linked C/N truncation and non-FUN mineral roundoff correction."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.soil_biogeochemistry import SoilBiogeochemistryState
from ..state.soil_nitrogen import SoilNitrogenState


class SoilPrecisionControl(NamedTuple):
    state: SoilBiogeochemistryState
    carbon_truncation: jax.Array  # per-layer gC/m3, accumulate in checkpoint sink
    nitrogen_truncation: jax.Array  # per-layer gN/m3, accumulate in checkpoint sink
    mineral_import: jax.Array  # per-layer gN/m3, source unjournaled roundoff addition
    valid: jax.Array


def soil_precision_control(state,carbon_threshold=1e-8,nitrogen_threshold=1e-8):
    """C12, split mineral N, non-FUN. Strict thresholds match the source.

    Thresholds act directly on concentrations despite the source parameter
    comments' area units. Truncate organic N whenever its linked C is tiny,
    even if N is large. Do not truncate small positive mineral N or disguise
    mineral corrections as organic truncation. Signed tiny pools are retained
    in the truncation receipts. Conditional gradients follow active branches.
    """
    c=jnp.asarray(state.carbon);n=state.nitrogen
    if c.shape!=jnp.shape(n.organic) or c.shape[:-1]!=jnp.shape(n.ammonium) or c.shape[:-1]!=jnp.shape(n.nitrate):
        raise ValueError('matching C/N pool and mineral layer axes required')
    cut=jnp.abs(c)<carbon_threshold
    # Source serial pool accumulation.
    def serial_sum(x):
        return jax.lax.scan(lambda acc,value:(acc+value,None),jnp.zeros(x.shape[:-1],x.dtype),jnp.moveaxis(x,-1,0))[0]
    ct=serial_sum(jnp.where(cut,c,0.));nt=serial_sum(jnp.where(cut,n.organic,0.))
    nh4=jnp.where((n.ammonium<0.)&(jnp.abs(n.ammonium)<nitrogen_threshold/1e4),0.,n.ammonium)
    no3=jnp.where((n.nitrate<0.)&(jnp.abs(n.nitrate)<nitrogen_threshold/1e4),0.,n.nitrate)
    new=SoilBiogeochemistryState(jnp.where(cut,0.,c),SoilNitrogenState(jnp.where(cut,0.,n.organic),nh4,no3))
    valid=(jnp.isfinite(carbon_threshold)&(carbon_threshold>0.)&jnp.isfinite(nitrogen_threshold)&(nitrogen_threshold>0.))
    valid=valid&jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(state)]))
    valid=valid&jnp.all(new.carbon>=0.)&jnp.all(new.nitrogen.organic>=0.)&jnp.all(nh4>=0.)&jnp.all(no3>=0.)
    return SoilPrecisionControl(new,ct,nt,(nh4-n.ammonium)+(no3-n.nitrate),valid)
