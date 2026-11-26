"""Native crown inverse and bounded size2dbh solve for cohort fusion."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.allometry import height_allometry,HeightParameters


class SizeDiameter(NamedTuple):
    diameter: object
    newton_steps: object
    bracket_steps: object
    falsi_steps: object
    residual: object
    valid: object


def size_to_diameter(size,guess,parameters,*,height_mode):
    """Original size2dbh Newton(10)/bracket(100)/Illinois(100) trajectory.

    Size is DBH^2*height in cm2 m. Physical derivatives use the implicit final
    equation, rather than derivatives of iteration counts. Failure is explicit.
    Source intermediate negative bracket guesses are proposals, not accepted
    physical states. They can fail evaluation while later guesses succeed.
    """
    size,guess,cap=jnp.broadcast_arrays(jnp.asarray(size),jnp.asarray(guess),jnp.asarray(parameters.maximum_diameter))
    equation_size=size
    equation_parameters=parameters
    # Iteration proposals can cross zero and have undefined derivatives.
    # Differentiate only the accepted physical root equation.
    size,guess,cap=jax.tree.map(jax.lax.stop_gradient,(size,guess,cap))
    parameters=jax.tree.map(jax.lax.stop_gradient,parameters)
    def height(d):return height_allometry(d,parameters,mode=height_mode)
    def evaluate(d):
        h=height(d)
        return d*d*h.value-size,2.*d*h.value+d*d*h.derivative,h.valid
    hc=height(cap);maximum=cap*cap*hc.value
    above=size>=maximum
    raw=jnp.sqrt(size/hc.value)
    f,slope,ok=evaluate(guess)
    valid=(jnp.isfinite(size)&(size>0.)&jnp.isfinite(guess)&(guess>0.)&hc.valid
        &jnp.isfinite(cap)&(cap>0.)&jnp.where(above,True,ok))
    z=guess;a=guess;af=f;zf=f
    zero=jnp.zeros(size.shape,jnp.int32)
    def newton(carry,_):
        a,af,z,zf,slope,root,done,running,count,valid=carry
        run=running&~done&(jnp.abs(slope)>=1e-12)
        next_a=z;next_af=zf
        trial=next_a-next_af/jnp.where(jnp.abs(slope)>=1e-12,slope,1.)
        value,derivative,evaluated=evaluate(trial)
        close=jnp.abs(next_a-trial)<1e-12*trial
        lucky=jnp.abs(value)<1e-30
        found=run&(close|lucky)&evaluated
        result=jnp.where(close,.5*(next_a+trial),trial)
        return (jnp.where(run,next_a,a),jnp.where(run,next_af,af),jnp.where(run,trial,z),
            jnp.where(run,value,zf),jnp.where(run,derivative,slope),jnp.where(found,result,root),
            done|found,run&~found&evaluated,count+run.astype(jnp.int32),valid&(~run|evaluated)),None
    (a,af,z,zf,slope,raw,done,_,newton_count,valid),_=jax.lax.scan(newton,
        (a,af,z,zf,slope,raw,above,~above,zero,valid),None,length=10)
    need=~done&valid
    bracket=af*zf<=-1e-30
    small=jnp.abs(zf-af)<100.*1e-12*a
    delta=jnp.where(small,100.*1e-12*a,jnp.maximum(jnp.abs(af*(z-a)/jnp.where(zf!=af,zf-af,1.)),100.*1e-12*a))
    def search(carry,index):
        z,zf,found,count=carry
        run=need&~found
        iti=index+1
        offset=jnp.where(iti%2==0,1.,-1.)*((iti+3)//2)
        trial=a+offset*delta
        value,_,_=evaluate(trial)
        found_now=af*value< -1e-30
        return (jnp.where(run,trial,z),jnp.where(run,value,zf),found|(run&found_now),count+run.astype(jnp.int32)),None
    (z,zf,bracket,bracket_count),_=jax.lax.scan(search,(z,zf,bracket,zero),jnp.arange(100))
    valid=valid&(~need|bracket)
    def falsi(carry,_):
        a,af,z,zf,zside,root,done,count,valid=carry
        run=need&valid&~done
        denominator=zf-af
        trial=(zf*a-af*z)/jnp.where(denominator!=0.,denominator,1.)
        close=jnp.abs(trial-a)<1e-12*jnp.maximum(trial,a)
        value,_,evaluated=evaluate(trial)
        lucky=jnp.abs(value)<1e-30
        found=run&(close|lucky)
        # Native convergence by step happens before the new function call.
        good=jnp.isfinite(trial)&(denominator!=0.)&(close|evaluated)
        upper=value*af<=-1e-30
        update=run&~found
        next_af=jnp.where(upper,jnp.where(zside,af*.5,af),value)
        next_zf=jnp.where(upper,value,jnp.where(~zside,zf*.5,zf))
        return (jnp.where(update&~upper,trial,a),jnp.where(update,next_af,af),
            jnp.where(update&upper,trial,z),jnp.where(update,next_zf,zf),jnp.where(update,upper,zside),
            jnp.where(found,trial,root),done|found,count+run.astype(jnp.int32),valid&(~run|good)),None
    (a,af,z,zf,_,raw,done,falsi_count,valid),_=jax.lax.scan(falsi,
        (a,af,z,zf,bracket,raw,done,zero,valid),None,length=100)
    # custom_root suppresses solver-path derivatives. Its solve callback uses
    # the already evaluated original bounded trajectory, avoiding a second solve.
    equation=lambda d:d*d*height_allometry(d,equation_parameters,mode=height_mode).value-equation_size
    linear=lambda g,y:y/g(jnp.ones_like(y))
    result=jax.lax.custom_root(equation,guess,lambda f,x:jax.lax.stop_gradient(raw),linear)
    residual=equation(result)
    valid=(valid&done&jnp.isfinite(result)&(result>0.)&jnp.isfinite(residual)
        &(jnp.abs(residual)<=1e-9*jnp.maximum(size,1.)))
    return SizeDiameter(result,newton_count,bracket_count,falsi_count,residual,valid)


class CrownInverse(NamedTuple):
    diameter: object  # positive candidate; ignore when source_unset=True
    source_area: object  # source in/out c_area, total cohort m2 (may change on damage branch)
    source_unset: object  # native capped inverse asks the caller to use its fallback
    solver: object  # SizeDiameter for leaf mode 4, None for power inverses
    valid: object


def crown_area_inverse(area,number,guess,height_parameters,leaf_parameters,crown_parameters,
        spread,crown_reduction,*,height_mode,leaf_mode,active=True):
    """Native carea_allom inverse, with explicit capped-result sentinel mask.

    Source damage adjustment is division in power inverses and multiplication
    in mode 4; preserve that difference and the mutated c_area receipt.
    A capped inverse is not solver failure: fusion must apply its documented
    mean-diameter/ForceDBH fallback when source_unset is set.
    """
    if leaf_mode not in (1,2,3,4,5):raise ValueError('leaf mode must be 1..5')
    m=jnp.asarray(active,bool)
    area,number,guess,minimum,maximum,exponent,s,damage,cap=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(area,1.),(number,1.),(guess,1.),(crown_parameters.minimum_coefficient,1.),
         (crown_parameters.maximum_coefficient,1.),(leaf_parameters.p2+crown_parameters.exponent_difference,1.),
         (spread,.5),(crown_reduction,0.),(leaf_parameters.maximum_diameter,100.)]))
    coefficient=s*maximum+(1.-s)*minimum
    local=area/number
    adjusted=local*(1.-damage) if leaf_mode==4 else local/(1.-damage)
    size=(adjusted/coefficient)**(1./exponent)
    solver=None
    if leaf_mode==4:
        defaults=(1.,-.1 if height_mode==2 else .7,1. if height_mode!=4 else -.02,100.)
        hp=HeightParameters(*(jnp.where(m,x,fallback) for x,fallback in zip(height_parameters,defaults)))
        solver=size_to_diameter(size,jnp.minimum(guess,cap),hp,height_mode=height_mode)
        diameter=solver.diameter
    else:diameter=size
    unset=(leaf_mode!=2)&(diameter>=cap)
    valid=(jnp.isfinite(area)&(area>0.)&jnp.isfinite(number)&(number>0.)&jnp.isfinite(guess)&(guess>0.)
        &jnp.isfinite(coefficient)&(coefficient>0.)&jnp.isfinite(exponent)&(exponent!=0.)
        &jnp.isfinite(s)&(s>=0.)&(s<=1.)&jnp.isfinite(damage)&(damage>=0.)&(damage<1.)
        &jnp.isfinite(cap)&(cap>0.)&jnp.isfinite(diameter)&(diameter>0.))
    if solver is not None:
        valid=valid&solver.valid&jnp.where(m,jnp.asarray(height_parameters.maximum_diameter)==cap,True)
    return CrownInverse(jnp.where(m,diameter,0.),jnp.where(m,adjusted*number,0.),m&unset,solver,jnp.where(m,valid,True))
