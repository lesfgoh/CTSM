"""Actual pre/post-drainage physical fields for the selected soil/gas stage."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from ..biogeophys.phase_change import decode_enthalpy
from ..biogeophys.soil_domain import hydrologic_grid,hydrologic_parameters
from ..biogeophys.soil_water import matric_suction
from ..biogeochem.decomposition_scalars import decomposition_soil_potential
from ..biogeochem.methane_diffusion import GasSnow
from ..biogeochem.organic_transport import OrganicTransportGrid
from .soil_biogeochemistry import SoilDrainageForcing


class SoilGasPhysicalBoundary(NamedTuple):
    reaction_forcing: object
    gas_forcing: object
    drainage: SoilDrainageForcing
    organic_grid: OrganicTransportGrid
    surface_runoff: jax.Array
    snow_depth: jax.Array
    valid: jax.Array


def physical_surface_runoff(water):
    """Source qflx_surf from actual routes, or its accepted-record mean."""
    if water.record_surface_runoff is not None:return water.record_surface_runoff
    surface=jnp.asarray(water.surface.runoff)
    for routed in (water.saturation_surface,water.collapse_surface,water.unresolved_surface,
                   water.topology_surface,water.drainage_surface):
        if routed is not None:surface=surface+routed.runoff
    return surface


def soil_drainage_boundary(water, grid):
    """Map post-drainage water and the source runoff used for leaching."""
    return SoilDrainageForcing(
        water.state.soil.liquid, grid.interfaces, grid.thickness,
        water.aquifer.baseflow, physical_surface_runoff(water))


def _pre_drainage_fields(pre, grid, hg, hp, reaction_template, nd):
    dz = hg.thickness
    potential=decomposition_soil_potential(pre.soil.liquid[:nd],dz[:nd],hp.porosity[:nd],
        hp.saturated_suction[:nd],hp.exponent[:nd])
    static=reaction_template.soil
    rs=static._replace(temperature=pre.soil.temperature[:nd],porosity=hp.porosity[:nd],
        exponent=hp.exponent[:nd],potential=potential.value,
        total_water_volume=(pre.soil.liquid[:nd]/1000.+pre.soil.ice[:nd]/917.)/dz[:nd],
        liquid=pre.soil.liquid[:nd],thickness=dz[:nd])
    rf=reaction_template._replace(soil=rs,depth=hg.centers[:nd])
    organic_grid = OrganicTransportGrid(
        grid.centers[:nd+1], grid.interfaces[:nd+2], grid.thickness[:nd])
    return rf, organic_grid, hp.saturated_suction[:nd], potential.valid


def pre_drainage_reaction_boundary(pre, grid, hydraulics, reaction_template, gas_layers):
    """Map CENTURY inputs independently of the post-drainage state."""
    nd = jnp.size(reaction_template.soil.temperature)
    if pre is None or not (0 < nd <= gas_layers <= grid.centers.size and nd < grid.centers.size):
        raise ValueError('pre-drainage snapshot and leading decomposition layers required')
    hg = hydrologic_grid(grid, gas_layers)
    hp = hydrologic_parameters(hydraulics, grid, gas_layers)
    return _pre_drainage_fields(pre, grid, hg, hp, reaction_template, nd)


def soil_gas_physical_boundary(water,grid,hydraulics,reaction_template,gas_template,*,ground_temperature):
    """Pointwise completed source-groundwater proposal, not an adaptive trial.

    Templates supply held plant, atmospheric and static BGC inputs. Every
    prognostic soil/snow/water field is replaced from actual snapshots.
    The caller owns acceptance, complete water-store mapping and clock hold.
    This adapter does not turn adaptive endpoints into source-length records.
    """
    if water.pre_drainage is None or getattr(water.aquifer,'drainage',None) is None:
        raise ValueError('completed source pre/post-drainage snapshots required')
    pre=water.pre_drainage;post=water.state
    if jnp.ndim(post.soil.liquid)!=1:
        raise ValueError('pointwise physical column required; vmap across sites')
    nd=jnp.size(reaction_template.soil.temperature);ng=jnp.size(gas_template.soil.temperature)
    if not 0<nd<=ng<=grid.centers.size or nd>=grid.centers.size or post.soil.liquid.size!=grid.centers.size:
        raise ValueError('leading decomposition/gas/all-ground mapping required')
    hg=hydrologic_grid(grid,ng);hp=hydrologic_parameters(hydraulics,grid,ng)
    dz=hg.thickness
    rf, organic_grid, _, potential_valid = _pre_drainage_fields(
        pre, grid, hg, hp, reaction_template, nd)
    gs=gas_template.soil._replace(temperature=post.soil.temperature[:ng],ground_temperature=ground_temperature,
        porosity=hp.porosity,suction=hp.saturated_suction,exponent=hp.exponent,
        water_volume=(post.soil.liquid[:ng]/1000.+post.soil.ice[:ng]/917.)/dz,
        liquid=post.soil.liquid[:ng],ice=post.soil.ice[:ng],thickness=dz)
    snow=post.snow
    if isinstance(snow,SnowLayers):
        mass=snow.water;energy=snow.enthalpy;depth=snow.depth
    else:
        mass=jnp.atleast_1d(snow.water);energy=jnp.atleast_1d(snow.enthalpy);depth=jnp.atleast_1d(snow.depth)
    phase=decode_enthalpy(mass,energy)
    unresolved=False if water.unresolved_snow_mask is None else water.unresolved_snow_mask
    active=(mass>0.)&~jnp.asarray(unresolved,dtype=bool)
    # Physical layers use active leading slots; native gas snow uses allocated
    # negative-index slots, active at the bottom. Preserve layer order, not
    # merely the total snow resistance, across this representation boundary.
    count=jnp.sum(active);index=jnp.arange(mass.size)-(mass.size-count)
    align=lambda x:jnp.where(index>=0,jnp.take(x,jnp.clip(index,0,mass.size-1)),0.)
    gas_snow=GasSnow(align(phase.temperature),align(jnp.where(active,depth,0.)),
        align(jnp.where(active,phase.liquid,0.)),align(jnp.where(active,phase.ice,0.)),index>=0)
    topology_valid=jnp.all(active==(jnp.arange(mass.size)<count))
    gf=gas_template._replace(soil=gs,snow=gas_snow,nodes=hg.centers,interfaces=hg.interfaces,
        potential_mm=matric_suction(gs.liquid,hg,hp),surface_water=post.surface.water,
        production=gas_template.production._replace(temperature=gs.temperature,thickness=dz))
    # Keep source qflx_drain separate from qflx_drain_perched. Do not feed
    # combined runoff (which also includes topology discard) into N leaching.
    drainage=soil_drainage_boundary(water,grid)
    surface=drainage.surface_runoff
    valid=(water.valid&potential_valid&jnp.all(phase.valid)&topology_valid&jnp.isfinite(ground_temperature)
        &jnp.all(jnp.abs(reaction_template.soil.organic_matter-gs.organic_matter[:nd])<1e-12)
        &jnp.isfinite(surface)&(surface>=0.))
    return SoilGasPhysicalBoundary(rf,gf,drainage,organic_grid,surface,jnp.sum(depth),valid)
