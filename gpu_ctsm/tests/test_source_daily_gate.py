import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.source_calendar import source_daily_dynamics_gate


def test_original_compiled_first_step_gate_not_midnight_grouping():
    ref=json.loads((Path(__file__).parents[1]/'fixtures/source_daily_gate_reference.json').read_text())['cases']
    out=jax.jit(source_daily_dynamics_gate)(jnp.array([x['tod'] for x in ref]),jnp.array([x['timestep'] for x in ref]))
    assert jnp.all(out.valid)
    np.testing.assert_array_equal(out.due,[x['due'] for x in ref])
    assert not out.due[0] and out.due[1]


def test_invalid_phase_inputs_do_not_authorize_daily_dynamics():
    out=source_daily_dynamics_gate(jnp.array([-1.,86400.,.5,jnp.nan]),1800.)
    assert not jnp.any(out.valid|out.due)
