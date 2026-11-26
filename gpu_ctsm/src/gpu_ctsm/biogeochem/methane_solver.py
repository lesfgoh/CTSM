"""Native ch4_tran faces, Crank–Nicolson solve and concentration safeguards."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.soil_thermal import tridiagonal_solve


class GasDiffusionStep(NamedTuple):
    concentration: jax.Array  # N+1,CH4/O2, virtual + resolved, total-volume
    relative: jax.Array  # N+2,CH4/O2, includes fixed atmosphere, after safeguards
    raw_relative: jax.Array
    lower_face: jax.Array  # N+1,2; material rows
    upper_face: jax.Array
    lower: jax.Array  # N+2,2; native atmospheric row included
    diagonal: jax.Array
    upper: jax.Array
    rhs: jax.Array
    raw_surface_flux: jax.Array  # positive out; O2 is independent diagnostic
    surface_flux: jax.Array  # native corrected CH4, diagnostic O2
    methane_positivity_mass: jax.Array  # mol/m2, paired with flux subtraction
    oxygen_correction_mass: jax.Array  # signed mol/m2, source unjournaled safeguard
    scheme_exchange: jax.Array  # mol/m2, before native CH4 balance absorption
    native_methane_residual: jax.Array  # native pre-balance-correction check
    methane_balance_adjustment: jax.Array  # mol/m2/s added to CH4 flux
    mass_residual: jax.Array  # final journals; no double counting C correction
    matrix_residual: jax.Array
    valid: jax.Array


def gas_diffusion_step(phase,diffusivity,conductance,soil_thickness,surface_thickness,source,
        timestep,water_table_layer,*,saturated=False):
    """One native solve with constant explicit sources and both gas species.

    Pointwise column; vmap columns. Native ch4_tran uses dtime_ch4 in its solve
    but the final balance uses the land timestep. This routine requires the
    full step; caller must not invent repeated/subcycled source application.
    The default source driver sets dtime_ch4 = dtime. No gas/host commit here.
    """
    dz=jnp.asarray(soil_thickness);n=dz.size;m=n+1;dt=jnp.asarray(timestep);jwt=jnp.asarray(water_table_layer)
    if dz.ndim!=1 or n<1 or phase.capacity.shape!=(m,2) or diffusivity.value.shape!=(m,2) or jnp.shape(source)!=(m,2):
        raise ValueError('pointwise physical/virtual layer and two-species mapping required')
    h=jnp.concatenate((jnp.atleast_1d(surface_thickness),dz));d=diffusivity.value;henry=phase.henry;old=phase.relative
    rows=jnp.arange(m)
    # Both sides of the WT interface use the left gas-layer Henry resistance.
    left_resistance=h[:-1,None]/d[:-1]
    if not saturated:left_resistance=left_resistance*jnp.where((rows[:-1]==jwt)[:,None],henry[1:-1],1.)
    face=2./(left_resistance+h[1:,None]/d[1:])
    ground=conductance.value;safe_ground=jnp.where(ground>0.,ground,1.)
    atmospheric_weight=henry[0] if saturated else jnp.ones(2,dtype=d.dtype)
    boundary=jnp.where(ground>0.,1./(atmospheric_weight/safe_ground+h[0]/(d[0]*2.)),0.)
    dm=jnp.concatenate((boundary[None,:],face));dp=jnp.concatenate((face,jnp.zeros((1,2),dtype=d.dtype)))
    next_self=jnp.where(((rows==jwt)&(rows<n)&(not saturated))[:,None],henry[1:],1.)
    previous=jnp.ones((m,2),dtype=d.dtype)
    # Native final-layer branch multiplies Henry even for N=1,sat=1.
    transition=(rows>0)&(rows==jwt+1)&((rows==n)|(not saturated))
    previous=jnp.where(transition[:,None],henry[:-1],previous)
    previous=previous.at[0].set(henry[1] if saturated else jnp.ones(2,dtype=d.dtype))
    rhs_previous=previous.at[0].set(atmospheric_weight)
    scale=.5/h[:,None]
    lower_material=-scale*dm*previous
    diagonal_material=phase.capacity/dt+scale*(dp*next_self+dm)
    upper_material=-scale*dp
    lower=jnp.concatenate((jnp.zeros((1,2),d.dtype),lower_material))
    diagonal=jnp.concatenate((jnp.ones((1,2),d.dtype),diagonal_material))
    upper=jnp.concatenate((jnp.zeros((1,2),d.dtype),upper_material))
    after=jnp.concatenate((old[2:],jnp.zeros((1,2),d.dtype)))
    diffusion_old=dp*(after-old[1:]*next_self)-dm*(old[1:]-old[:-1]*rhs_previous)
    rhs_material=phase.capacity/dt*old[1:]+scale*diffusion_old+jnp.asarray(source)
    rhs=jnp.concatenate((old[:1],rhs_material))
    raw=tridiagonal_solve(lower.T,diagonal.T,upper.T,rhs.T).T
    matrix=diagonal*raw+lower*jnp.concatenate((jnp.zeros((1,2),d.dtype),raw[:-1]))+upper*jnp.concatenate((raw[1:],jnp.zeros((1,2),d.dtype)))
    matrix_residual=matrix-rhs
    flux=dm[0]*((raw[1]+old[1])/2.-old[0]*atmospheric_weight)
    deficit=jnp.sum(jnp.where(raw[1:,0]<0.,-raw[1:,0]*phase.capacity[:,0]*h,0.))
    carbon=raw[:,0].at[1:].set(jnp.maximum(raw[1:,0],0.))
    oxygen=raw[:,1].at[1:].set(jnp.minimum(jnp.maximum(raw[1:,1],1e-12),old[0,1]/phase.capacity[:,1]))
    relative=jnp.stack((carbon,oxygen),axis=-1)
    concentration=relative[1:]*phase.capacity
    oxygen_correction=jnp.sum((relative[1:,1]-raw[1:,1])*phase.capacity[:,1]*h)
    prebalance_flux=flux.at[0].add(-deficit/dt)
    old_total=old[1:]*phase.capacity
    change=jnp.sum((concentration-old_total)*h[:,None],axis=0)
    inputs=jnp.sum(jnp.asarray(source)*h[:,None],axis=0)*dt
    native_residual=change[0]+prebalance_flux[0]*dt-inputs[0]
    balance_valid=jnp.isfinite(native_residual)&(jnp.abs(native_residual)<1e-8)
    adjustment=jnp.where(balance_valid,-native_residual/dt,0.)
    final_flux=prebalance_flux.at[0].add(adjustment)
    # Independent face mismatch receipt. The native matrix/RHS use different
    # atmospheric Henry factors when saturated; preserve their distinction.
    boundary_exchange=dt*.5*dm[0]*old[0]*(rhs_previous[0]-previous[0])
    upper_old=dp[:-1]*(old[2:]-old[1:-1]*next_self[:-1])
    upper_new=dp[:-1]*(raw[2:]-raw[1:-1]*next_self[:-1])
    lower_old=dm[1:]*(old[2:]-old[1:-1]*rhs_previous[1:])
    lower_new=dm[1:]*(raw[2:]-raw[1:-1]*previous[1:])
    internal_exchange=-dt*.5*jnp.sum(upper_old+upper_new-lower_old-lower_new,axis=0)
    exchange=boundary_exchange+internal_exchange
    # Native C balance adjustment already absorbs scheme discrepancy; O2 has
    # no native flux journal, so its diagnostic keeps correction/exchange explicit.
    residual=change+final_flux*dt-inputs+jnp.array([0.,1.])*exchange-jnp.array([0.,oxygen_correction])
    valid=(phase.valid&diffusivity.valid&conductance.valid&balance_valid&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(surface_thickness)&(surface_thickness>0.)&jnp.all(jnp.isfinite(dz)&(dz>0.))
        &jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=n)&((jwt==0) if saturated else True)
        &jnp.all(jnp.isfinite(source))&jnp.all(jnp.isfinite(concentration)&(concentration>=0.))
        &jnp.all(jnp.isfinite(matrix_residual)&(jnp.abs(matrix_residual)<1e-10*(1.+jnp.abs(rhs))))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-9)))
    return GasDiffusionStep(concentration,relative,raw,dm,dp,lower,diagonal,upper,rhs,flux,final_flux,
        deficit,oxygen_correction,exchange,native_residual,adjustment,residual,matrix_residual,valid)
