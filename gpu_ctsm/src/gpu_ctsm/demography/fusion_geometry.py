"""Default native cohort-fusion geometry; inventory mutation is a separate step."""
from typing import NamedTuple
import jax.numpy as jnp
from ..biogeochem.allometry import height_allometry
from ..biogeochem.diameter import correct_diameter
from ..biogeophys.vegetation_geometry import crown_area
from ..biogeophys.crown_inverse import crown_area_inverse


class FusionGeometry(NamedTuple):
    diameter: object
    height: object
    number: object
    crown_area: object  # source c_area after inverse or capped fallback
    original_crown_area: object
    used_cap_fallback: object
    valid: object


def fuse_geometry(diameter1,number1,diameter2,number2,height_parameters,leaf_parameters,
        crown_parameters,woody_parameters,spread,crown_reduction,fused_structural_mass,
        fused_canopy_trim,leaf_elongation,stem_elongation,*,woody,height_mode,leaf_mode,
        wood_mode,sapwood_mode=1,active=True):
    """EDCohortDynamicsMod conserve_crownarea_and_number_not_dbh branch.

    Call only after eligibility and number-weighted plant-pool fusion. Keep the
    current cohort's elongations. The capped inverse selects weighted DBH and,
    for woody PFTs only, ForceDBH against the already fused structural pool.
    Source inverse damage mutation is retained in c_area, even where this
    differs from a new forward crown evaluation. This does not fuse inventories
    or certify a complete demographic transaction.
    """
    m=jnp.asarray(active,bool)
    d1,n1,d2,n2=jnp.broadcast_arrays(*(jnp.where(m,x,1.) for x in
        (diameter1,number1,diameter2,number2)))
    n=n1+n2
    h1=height_allometry(d1,height_parameters,mode=height_mode,active=m)
    h2=height_allometry(d2,height_parameters,mode=height_mode,active=m)
    c1=crown_area(d1,h1,leaf_parameters,crown_parameters,spread,crown_reduction,
        leaf_mode=leaf_mode,active=m)
    c2=crown_area(d2,h2,leaf_parameters,crown_parameters,spread,crown_reduction,
        leaf_mode=leaf_mode,active=m)
    original=c1.value*n1+c2.value*n2
    inverse=crown_area_inverse(original,n,d1,height_parameters,leaf_parameters,
        crown_parameters,spread,crown_reduction,height_mode=height_mode,
        leaf_mode=leaf_mode,active=m)
    fallback=inverse.source_unset
    mean=(n1*d1+n2*d2)/n
    correction_valid=jnp.ones_like(m)
    if woody:
        correction=correct_diameter(mean,fused_structural_mass,height_parameters,
            leaf_parameters,woody_parameters,fused_canopy_trim,crown_reduction,
            leaf_elongation,stem_elongation,woody=True,height_mode=height_mode,
            leaf_mode=leaf_mode,wood_mode=wood_mode,sapwood_mode=sapwood_mode,
            active=m&fallback)
        corrected=correction.diameter
        correction_valid=correction.valid
    else:corrected=mean
    diameter=jnp.where(fallback,corrected,inverse.diameter)
    height=height_allometry(diameter,height_parameters,mode=height_mode,active=m)
    forward=crown_area(diameter,height,leaf_parameters,crown_parameters,spread,
        crown_reduction,leaf_mode=leaf_mode,active=m)
    area=jnp.where(fallback,n*forward.value,inverse.source_area)
    valid=(jnp.isfinite(n1)&(n1>0.)&jnp.isfinite(n2)&(n2>0.)&c1.valid&c2.valid
        &inverse.valid&height.valid&jnp.where(fallback,correction_valid&forward.valid,True))
    return FusionGeometry(jnp.where(m,diameter,0.),jnp.where(m,height.value,0.),
        jnp.where(m,n,0.),jnp.where(m,area,0.),jnp.where(m,original,0.),m&fallback,
        jnp.where(m,valid,True))
