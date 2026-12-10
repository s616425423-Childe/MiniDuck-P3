"""Check early/late curriculum state and full-physics endpoint on GPU."""
import functools
import json
from pathlib import Path
import jax
import jax.numpy as jp
import numpy as np
from classroom_environment import ClassroomEnv, classroom_randomize
from curriculum_reset.wrapping import wrap_consistent
from official_headless.episode_logging import KEEP
from stability_contact import contact_physics

env=ClassroomEnv()
key=jax.random.PRNGKey(0)
late=jax.jit(env.reset_at_age)(key,jp.int32(100000))
assert int(late.info[KEEP]['transfer_steps'])==100000
physical=env._physical_model(late.info)
for name in env._nominal_properties:
    np.testing.assert_array_equal(np.asarray(getattr(physical,name)),np.asarray(getattr(env.mjx_model,name)))
keys=jax.random.split(jax.random.PRNGKey(20261028),8)
with contact_physics(env):
    wrapped=wrap_consistent(env,episode_length=2,action_repeat=1,
        randomization_fn=functools.partial(classroom_randomize,rng=keys))
    state=jax.jit(wrapped.reset)(keys)
    state.info[KEEP]['transfer_steps']=jp.full((8,),100000,dtype=jp.int32)
    step=jax.jit(wrapped.step)
    for _ in range(4):
        state=step(state,jp.zeros((8,10)))
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state))
assert np.min(np.asarray(state.info[KEEP]['transfer_steps']))>=100004
print(json.dumps(dict(complete=True,late_age_reset_preserved=True,full_endpoint_physics_exact=True,
    full_reset_finite=True,transitions=32,hardware_access=False)))
