"""Source height/maximum-leaf allometries and leaf/root/storage targets."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class HeightParameters(NamedTuple):
    p1: jax.Array
    p2: jax.Array
    p3: jax.Array
    maximum_diameter: jax.Array  # source dbh_maxheight, cm


class LeafParameters(NamedTuple):
    p1: jax.Array
    p2: jax.Array
    p3: jax.Array
    wood_density: jax.Array
    carbon_to_biomass: jax.Array
    specific_leaf_area: jax.Array  # source slatop, m2/gC
    maximum_diameter: jax.Array


class AllometricValue(NamedTuple):
    value: jax.Array
    derivative: jax.Array  # source total derivative wrt diameter, cm
    valid: jax.Array


class InverseHeight(NamedTuple):
    value: jax.Array  # diameter, cm
    derivative: jax.Array  # native diagnostic dd/dh, not necessarily AD derivative
    valid: jax.Array


def diameter_from_height(height,parameters,*,mode,active=True):
    """Native h2d modes 1..5, including the legacy Martinez-Cano diagnostic.

    The source Martinez-Cano derivative has a subtraction where analytic AD
    has addition. Preserve that diagnostic independently of the derivative of
    the actual inverse value. There is no max-diameter clipping in h2d_allom.
    """
    if mode not in (1,2,3,4,5):raise ValueError('inverse height mode must be 1..5 (static)')
    m=jnp.asarray(active,bool)
    h,p1,p2,p3=jnp.broadcast_arrays(*(jnp.where(m,x,fallback) for x,fallback in
        [(height,1.),(parameters.p1,0. if mode==4 else 10.),
         (parameters.p2,-.1 if mode==2 else 1.),(parameters.p3,.1 if mode==4 else 1.)]))
    domain=jnp.ones_like(h,dtype=bool)
    if mode==1:
        d=10.**((jnp.log10(h)-p2)/p1)
        diagnostic=1./(p1*10.**p2*d**(p1-1.))
    elif mode==2:
        x=jnp.log1p(-h/p1)/p2
        d=x**(1./p3)
        diagnostic=-x**(1./p3-1.)/(p2*p3*(p1-h))
        domain=(h<p1)&(x>0.)
    elif mode==3:
        d=(h/p1)**(1./p2)
        diagnostic=(1./p2)*(1./p1)**(1./p2)*h**(1./p2-1.)
    elif mode==4:
        discriminant=p2**2+4.*jnp.log(h*jnp.exp(-p1))*p3
        root=(-p2+jnp.sqrt(discriminant))/(2.*p3)
        d=jnp.exp(root)
        slope=jnp.exp(p1)*(p3*2.*d**(p2-1.)*jnp.log(d)*jnp.exp(p3*jnp.log(d)**2)
            +p2*d**(p2-1.)*jnp.exp(p3*jnp.log(d)**2))
        diagnostic=1./slope
        domain=(discriminant>=0.)&(p3!=0.)
    else:
        d=((h*p3)/(p1-h))**(1./p2)
        diagnostic=(((1./p2)*(h*p3)**(1./p2-1.))*((p1-h)**(1./p2))
            -((1./p2)*(p1-h)**(1./p2-1.))*((h*p3)**(1./p2)))/((p1-h)**(1./p2))**2
        domain=h<p1
    valid=(domain&jnp.isfinite(h)&(h>0.)&jnp.isfinite(p1)&jnp.isfinite(p2)&jnp.isfinite(p3)
        &jnp.isfinite(d)&(d>0.)&jnp.isfinite(diagnostic))
    return InverseHeight(jnp.where(m,d,0.),jnp.where(m,diagnostic,0.),jnp.where(m,valid,True))


def height_allometry(diameter,parameters,*,mode,active=True):
    """FatesAllometryMod d2h modes 1..5; p1 already includes site E for mode 4."""
    if mode not in (1,2,3,4,5):raise ValueError('height mode must be 1..5 (static)')
    m=jnp.asarray(active,bool)
    d,p1,p2,p3,cap=jnp.broadcast_arrays(*(jnp.where(m,x,fallback) for x,fallback in
        [(diameter,1.),(parameters.p1,1.),(parameters.p2,-.1 if mode==2 else 1.),
         (parameters.p3,1.),(parameters.maximum_diameter,10.)]))
    # At the exact cap the source derivative is zero, rather than min's tie derivative.
    x=jnp.where(d<cap,d,cap)
    if mode==1:
        value=10.**(jnp.log10(x)*p1+p2)
        deriv=p1*10.**p2*x**(p1-1.)
    elif mode==2:
        value=-p1*jnp.expm1(p2*x**p3)
        deriv=-p1*jnp.exp(p2*x**p3)*p3*p2*x**(p3-1.)
    elif mode==3:
        value=p1*x**p2;deriv=p1*p2*x**(p2-1.)
    elif mode==4:
        value=jnp.exp(p1+p2*jnp.log(x)+p3*jnp.log(x)**2)
        deriv=value*(p2+2.*p3*jnp.log(x))/x
    else:
        value=p1*x**p2/(p3+x**p2)
        deriv=p1*p2*p3*x**(p2-1.)/(p3+x**p2)**2
    deriv=jnp.where(d<cap,deriv,0.)
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(cap)&(cap>0.)
        &jnp.isfinite(p1)&jnp.isfinite(p2)&jnp.isfinite(p3)
        &jnp.isfinite(value)&(value>0.)&jnp.isfinite(deriv))
    return AllometricValue(jnp.where(m,value,0.),jnp.where(m,deriv,0.),valid)


def maximum_leaf_allometry(diameter,height,parameters,*,mode,active=True):
    """blmax_allom modes 1..5; height includes its source diameter derivative.

    Preserve mode 1's lack of c2b division. Modes 4/5 use the supplied source
    height, so callers must compose height_allometry for the total AD derivative.
    """
    if mode not in (1,2,3,4,5):raise ValueError('leaf mode must be 1..5 (static)')
    m=jnp.asarray(active,bool)
    d,h,dh,p1,p2,p3,rho,c2b,sla,cap=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(diameter,1.),(height.value,1.),(height.derivative,0.),(parameters.p1,1.),
         (parameters.p2,1.),(parameters.p3,1.),(parameters.wood_density,1.),
         (parameters.carbon_to_biomass,2.),(parameters.specific_leaf_area,1.),(parameters.maximum_diameter,10.)]))
    x=d if mode==2 else jnp.where(d<cap,d,cap)
    if mode==1:
        value=p1*x**p2*rho**p3;deriv=p1*p2*x**(p2-1.)*rho**p3
    elif mode in (2,3):
        value=p1*x**p2/c2b;deriv=p1*p2*x**(p2-1.)/c2b
    elif mode==4:
        value=p1*(x*x*h)**p2*sla**p3/c2b;deriv=p2*value*(2./x+dh/h)
    else:
        value=p1*x**p2*h**p3/c2b;deriv=value*(p2/x+p3*dh/h)
    if mode!=2:deriv=jnp.where(d<cap,deriv,0.)
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(cap)&(cap>0.)
        &jnp.isfinite(p1)&jnp.isfinite(p2)&jnp.isfinite(p3)
        &jnp.isfinite(value)&(value>=0.)&jnp.isfinite(deriv))
    if mode==1:valid &= jnp.isfinite(rho)&(rho>0.)
    if mode!=1:valid &= jnp.isfinite(c2b)&(c2b>0.)
    if mode in (4,5):valid &= jnp.where(m,height.valid,True)&jnp.isfinite(h)&(h>0.)&jnp.isfinite(dh)
    if mode==4:valid &= jnp.isfinite(sla)&(sla>0.)
    return AllometricValue(jnp.where(m,value,0.),jnp.where(m,deriv,0.),valid)


class LeafRootTargets(NamedTuple):
    leaf: jax.Array
    fine_root: jax.Array
    storage: jax.Array
    flushed_leaf: jax.Array  # bleaf with elongation=1; respiration throttling target
    valid: jax.Array


def leaf_root_targets(maximum_leaf,canopy_trim,crown_reduction,leaf_elongation,
        root_elongation,root_to_leaf,cushion,*,root_mode=1,storage_mode=1,active=True):
    """bleaf, bfineroot and bstore_allom on a supplied blmax result.

    Root mode 1 trims roots, mode 2 does not; neither uses crown damage.
    Storage mode 1 uses damaged/trimmed fully-flushed leaf, mode 2 untrimmed
    maximum leaf. Storage targets are independent of current elongation.
    """
    if root_mode not in (1,2) or storage_mode not in (1,2):raise ValueError('root/storage modes must be 1 or 2')
    m=jnp.asarray(active,bool)
    maximum,trim,damage,el,er,l2fr,cushion=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(maximum_leaf.value,0.),(canopy_trim,1.),(crown_reduction,0.),(leaf_elongation,1.),
         (root_elongation,1.),(root_to_leaf,1.),(cushion,1.)]))
    flushed=maximum*trim*(1.-damage)
    root=maximum*l2fr*(trim if root_mode==1 else 1.)*er
    storage=(flushed if storage_mode==1 else maximum)*cushion
    valid=jnp.where(m,maximum_leaf.valid,True)
    for x in (trim,damage,el,er):valid &= jnp.isfinite(x)&(x>=0.)&(x<=1.)
    for x in (maximum,l2fr,cushion):valid &= jnp.isfinite(x)&(x>=0.)
    return LeafRootTargets(*(jnp.where(m,x,0.) for x in (el*flushed,root,storage,flushed)),valid)


def allometric_targets(diameter,height_parameters,leaf_parameters,canopy_trim,crown_reduction,
        leaf_elongation,root_elongation,root_to_leaf,cushion,*,height_mode,leaf_mode,
        root_mode=1,storage_mode=1,active=True):
    """Compose the source target path using one shared PFT diameter cap."""
    height=height_allometry(diameter,height_parameters,mode=height_mode,active=active)
    maximum=maximum_leaf_allometry(diameter,height,leaf_parameters,mode=leaf_mode,active=active)
    targets=leaf_root_targets(maximum,canopy_trim,crown_reduction,leaf_elongation,
        root_elongation,root_to_leaf,cushion,root_mode=root_mode,storage_mode=storage_mode,active=active)
    shared=jnp.asarray(height_parameters.maximum_diameter)==jnp.asarray(leaf_parameters.maximum_diameter)
    return targets._replace(valid=targets.valid&jnp.where(active,shared,True))
