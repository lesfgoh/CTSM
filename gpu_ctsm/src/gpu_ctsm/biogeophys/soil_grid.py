"""Soil nodes/interfaces and explicit source-layer remapping, depths in metres."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SoilGrid(NamedTuple):
    centers: jax.Array
    interfaces: jax.Array  # includes surface zero; one more than centers
    thickness: jax.Array
    valid: jax.Array


def grid_from_interfaces(interfaces,centers=None):
    """Build one shared physical grid; the final axis is soil layer."""
    edges=jnp.asarray(interfaces)
    edges=edges.astype(jnp.result_type(edges,1.))
    if edges.ndim!=1 or edges.shape[0]<2:
        raise ValueError('interfaces must be a one-dimensional nonempty layer grid')
    z=.5*(edges[:-1]+edges[1:]) if centers is None else jnp.asarray(centers)
    if z.shape!=(edges.shape[0]-1,):raise ValueError('center/interface sizes disagree')
    dz=jnp.diff(edges)
    valid=(jnp.all(jnp.isfinite(edges))&(edges[0]==0.)&jnp.all(dz>0.)
           &jnp.all(jnp.isfinite(z)&(z>edges[:-1])&(z<edges[1:])))
    return SoilGrid(z,edges,dz,valid)


def exponential_soil_grid(layers=15,*,scale=.025,growth=.5):
    """Local initVerticalMod node-based 10SL_3.5m family, including deep layers.

    layers is the full thermal column size, not necessarily hydrologic depth.
    For 15 layers the nodes agree with the supplied ELM history coordinates.
    """
    if not isinstance(layers,int) or layers<2:
        raise ValueError('the exponential node grid requires at least two layers')
    z=scale*(jnp.exp(growth*(jnp.arange(1,layers+1)-.5))-1.)
    bottom=z[-1]+.5*(z[-1]-z[-2])
    edges=jnp.concatenate((jnp.zeros(1),.5*(z[:-1]+z[1:]),jnp.atleast_1d(bottom)))
    return grid_from_interfaces(edges,z)


def surface_input_interfaces(layers=10):
    """Source SoilStateInitTimeConstMod zisoifl convention.

    Uses an EXTRA exponential node below the last input layer to define its
    bottom edge. This is different from a truncated ten-node model column.
    """
    if not isinstance(layers,int) or layers<1:raise ValueError('layers must be positive')
    nodes=.025*(jnp.exp(.5*(jnp.arange(1,layers+2)-.5))-1.)
    return jnp.concatenate((jnp.zeros(1),.5*(nodes[:-1]+nodes[1:])))


class LayerMapping(NamedTuple):
    values: jax.Array
    coverage: jax.Array  # target depth fraction covered before any extrapolation
    weights: jax.Array  # target by source, row sums one when fully covered
    valid: jax.Array


def map_layer_properties(values,source_interfaces,target: SoilGrid,*,method,deep_policy):
    """Map intensive properties, not layer totals or checkpoint states.

    method='node' follows host piecewise-constant selection at target nodes.
    method='overlap' gives thickness-weighted layer means. deep_policy must
    explicitly be 'error' or 'repeat_last'. Coverage reports unextended depth.
    Values may have leading batch axes; both grids are shared and unbatched.
    """
    values=jnp.asarray(values)
    edges=jnp.asarray(source_interfaces)
    if edges.ndim!=1 or values.ndim<1 or values.shape[-1]!=edges.shape[0]-1:
        raise ValueError('source property and interface shapes disagree')
    if deep_policy not in ('error','repeat_last'):
        raise ValueError('deep_policy must be error or repeat_last')
    valid=target.valid&jnp.all(jnp.isfinite(edges))&(edges[0]==0.)&jnp.all(jnp.diff(edges)>0.)
    overlap=jnp.maximum(0.,jnp.minimum(target.interfaces[1:,None],edges[None,1:])
                        -jnp.maximum(target.interfaces[:-1,None],edges[None,:-1]))
    coverage=jnp.sum(overlap,axis=-1)/target.thickness
    if method=='node':
        index=jnp.searchsorted(edges[1:],target.centers,side='left')
        weights=jax.nn.one_hot(jnp.minimum(index,values.shape[-1]-1),values.shape[-1])
        if deep_policy=='error':valid &= jnp.all(target.centers<=edges[-1])
    elif method=='overlap':
        weights=overlap/target.thickness[:,None]
        if deep_policy=='repeat_last':weights=weights.at[:,-1].add(1.-coverage)
        else:valid &= jnp.all(coverage>=1.-1e-12)
    else:raise ValueError('method must be node or overlap')
    mapped=jnp.einsum('ts,...s->...t',weights,values)
    valid &= jnp.all(jnp.isfinite(values),axis=-1)
    return LayerMapping(mapped,coverage,weights,valid)
