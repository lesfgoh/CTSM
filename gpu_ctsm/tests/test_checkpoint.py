"""Full source state round-trip and strict restart incompatibility checks."""
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from test_source_record_runner import setup
from gpu_ctsm.io.checkpoint import save_checkpoint,load_checkpoint


def test_complete_source_checkpoint_preserves_accepted_phase_and_next_transition(tmp_path,monkeypatch):
    initial,run=setup(monkeypatch)
    first=run(initial,1800.)
    assert first.committed
    path=tmp_path/'member-2-cycle-0.npz'
    config=dict(member=2,source='pinned-local',calendar='noleap',record=1,forcing={'co2':400.})
    save_checkpoint(path,first.checkpoint,config)
    restored=load_checkpoint(path,initial,config)
    jax.tree.map(np.testing.assert_array_equal,restored,first.checkpoint)
    continued=run(restored,3600.)
    uninterrupted=run(first.checkpoint,3600.)
    assert continued.committed
    jax.tree.map(np.testing.assert_array_equal,continued.checkpoint,uninterrupted.checkpoint)
    with pytest.raises(ValueError,match='configuration'):
        load_checkpoint(path,initial,{**config,'member':3})
    with pytest.raises(ValueError,match='tree|schema'):
        load_checkpoint(path,initial._replace(site=initial.site._replace(soil_litter_flux=None)),config)


def test_damaged_payload_is_rejected_and_failed_save_keeps_previous_file(tmp_path,monkeypatch):
    state,_=setup(monkeypatch);path=tmp_path/'state.npz';config={'record':0}
    save_checkpoint(path,state,config)
    original=path.read_bytes()
    with pytest.raises(ValueError):save_checkpoint(path,state,{'nan':float('nan')})
    assert path.read_bytes()==original
    with np.load(path,allow_pickle=False) as source:
        arrays={key:source[key] for key in source.files}
    arrays['leaf_0']=arrays['leaf_0']+1.
    np.savez(path,**arrays)
    with pytest.raises(ValueError,match='checksum'):
        load_checkpoint(path,state,config)
