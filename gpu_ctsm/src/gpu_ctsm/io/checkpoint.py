"""Atomic, non-pickle full-PyTree restart files with explicit configuration."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import jax
import numpy as np


def _configuration(configuration):
    return json.loads(json.dumps(configuration,sort_keys=True,allow_nan=False))


def save_checkpoint(path,state,configuration):
    """Save an accepted complete member checkpoint, outside compiled kernels.

    configuration must identify source revisions, parameter/member mappings,
    forcing policies and calendar position. The caller supplies it explicitly
    and must only publish checkpoints after a successful model transaction.
    Every numerical leaf is retained, including clocks, lagged oxygen/TWS,
    carbon phase, optical memory and held daily exports. No pickle or dynamic
    class imports are used. A matching state template is required to restore.
    """
    pairs,tree=jax.tree_util.tree_flatten_with_path(state)
    arrays={};fields=[]
    for index,(keys,leaf) in enumerate(pairs):
        value=np.asarray(leaf)
        if value.dtype.kind not in 'biufc':raise ValueError('checkpoint leaves must be numerical arrays')
        name=f'leaf_{index}'
        arrays[name]=value
        fields.append(dict(name=name,path=jax.tree_util.keystr(keys),shape=list(value.shape),
            dtype=value.dtype.str,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    metadata=dict(version=1,tree=str(tree),fields=fields,configuration=_configuration(configuration))
    arrays['manifest']=np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False))
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,prefix=f'.{target.name}.',delete=False) as stream:
            temporary=Path(stream.name)
            np.savez_compressed(stream,**arrays)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,target)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def load_checkpoint(path,template,configuration,*,ignore_configuration_keys=()):
    """Restore exact NumPy leaf dtypes/shapes, rejecting incompatible restarts.

    The template supplies trusted Python types and static topology; its
    numerical values are ignored. Configuration equality is strict except for
    explicitly named keys supplied by the caller. Calendar or member changes
    must be deliberate model migrations, not implicit loads. Host NumPy leaves
    preserve FP64 even before enabling JAX's FP64 mode.
    """
    pairs,tree=jax.tree_util.tree_flatten_with_path(template)
    with np.load(path,allow_pickle=False) as archive:
        manifest=json.loads(str(archive['manifest']))
        if manifest.get('version')!=1:raise ValueError('unsupported checkpoint version')
        actual=_configuration(configuration)
        stored=manifest.get('configuration')
        if ignore_configuration_keys:
            ignored=set(ignore_configuration_keys)
            actual={key:value for key,value in actual.items() if key not in ignored}
            stored={key:value for key,value in stored.items() if key not in ignored}
        if stored!=actual:
            raise ValueError('checkpoint configuration mismatch')
        fields=manifest.get('fields',[])
        if manifest.get('tree')!=str(tree) or len(fields)!=len(pairs):
            raise ValueError('checkpoint tree mismatch')
        if set(archive.files)!={'manifest',*(f'leaf_{i}' for i in range(len(pairs)))}:
            raise ValueError('checkpoint leaf inventory mismatch')
        restored=[]
        for index,((keys,leaf),field) in enumerate(zip(pairs,fields)):
            expected=np.asarray(leaf);name=f'leaf_{index}';value=archive[name]
            if (field.get('name')!=name or field.get('path')!=jax.tree_util.keystr(keys)
                    or field.get('shape')!=list(expected.shape) or field.get('dtype')!=expected.dtype.str
                    or value.shape!=expected.shape or value.dtype!=expected.dtype):
                raise ValueError(f'checkpoint leaf schema mismatch: {name}')
            if hashlib.sha256(value.tobytes()).hexdigest()!=field.get('sha256'):
                raise ValueError(f'checkpoint checksum mismatch: {name}')
            restored.append(value.copy())
    return jax.tree_util.tree_unflatten(tree,restored)
