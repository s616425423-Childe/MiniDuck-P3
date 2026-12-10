"""Actual GPU wrapper, observation and physical-parameter checks; no PPO."""

import argparse
import functools
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import wrapper

from official_headless.environment import OfficialHeadless, config
from official_headless.episode_logging import preserve_terminal_transition
from official_headless.paths import ROOT, activate, verify_sources
from official_headless.protocol import Protocol

activate()
from playground.common import randomize


def wrap(env,**kwargs):
    return preserve_terminal_transition(wrapper.wrap_for_brax_training(env,full_reset=True,**kwargs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=ROOT/'reference/motion.npz')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--diagnostic-reference',action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Never overwrite prior checks')
    verify_sources()
    if not all(device.platform=='gpu' for device in jax.devices()):
        raise RuntimeError('An actual GPU check is required')
    cfg = config()
    cfg.noise_config.level = 0.
    cfg.push_config.enable = False
    env = OfficialHeadless(cfg,args.reference,args.diagnostic_reference)
    count = 16
    keys = jax.random.split(jax.random.PRNGKey(20261027),count)
    # The adapter changes the body id, not any official randomization range.
    if env.mj_model.body('trunk_assembly').id != randomize.TORSO_BODY_ID:
        raise ValueError('The physical torso cannot be a hard-coded massless frame')
    randomized, axes = randomize.domain_randomize(env.mjx_model,keys)
    if np.any(np.asarray(randomized.body_mass)<0.):
        raise ValueError('Negative randomized physical mass')
    plain = jax.jit(env.reset)(keys[0])
    protocol = Protocol(env._default_actuator,np.stack([env._lowers,env._uppers],axis=-1))
    def obs(state):
        return protocol.build(env.get_gyro(state.data),env.get_accelerometer(state.data),
            state.info['command'],env.get_actuator_joints_qpos(state.data.qpos),
            env.get_actuator_joints_qvel(state.data.qvel),
            state.obs['state'][69:71])
    np.testing.assert_allclose(plain.obs['state'],obs(plain),atol=2e-6,rtol=0.)
    action = jp.linspace(-.1,.1,10)
    sent = protocol.target(action)
    # For this sender parity check the simulated action delay is forced to0.
    # The training config itself retains the original action delay range.
    zero_delay_cfg = config()
    zero_delay_cfg.noise_config.level = 0.
    zero_delay_cfg.noise_config.action_max_delay = 1
    zero_delay_cfg.push_config.enable = False
    clean = OfficialHeadless(zero_delay_cfg,args.reference,args.diagnostic_reference)
    before = jax.jit(clean.reset)(keys[0])
    after = jax.jit(clean.step)(before,action)
    protocol.commit(action,sent)
    np.testing.assert_allclose(after.obs['state'],obs(after),atol=2e-6,rtol=0.)
    wrapped = wrap(env,episode_length=2,action_repeat=1,
        randomization_fn=functools.partial(randomize.domain_randomize,rng=keys))
    state = jax.jit(wrapped.reset)(keys)
    tree = jax.tree.structure(state)
    step = jax.jit(wrapped.step)
    for tick in range(8):
        state = step(state,jp.zeros((count,10)))
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state)):
            raise ValueError('Nonfinite actual wrapped state')
        if jax.tree.structure(state)!=tree:
            raise ValueError('Full-reset state tree changed')
        if tick%2==1:
            np.testing.assert_array_equal(state.info['truncation'],1.)
            np.testing.assert_array_equal(state.info['episode_done'],True)
    shapes = {key:list(value.shape) for key,value in state.obs.items()}
    if shapes!={'state':[16,73],'privileged_state':[16,172]}:
        raise ValueError('Unexpected original-style observation shape')
    paths = [p for directory in (ROOT/'official_headless',ROOT/'adapted/playground')
             for p in directory.rglob('*.py')]
    paths += [Path(__file__),ROOT/'train.py',ROOT/'build_reference.py',ROOT/'preview.py',ROOT/'test_baseline.py',ROOT/'sources.lock.json',
              args.reference,args.reference.parent/'report.json']
    report = dict(complete=True,hardware_access=False,optimizer_updates=0,new_policy_training_samples=0,
        software_environment_steps=count*8+1,diagnostic_reference_only=args.diagnostic_reference,
        observation_shapes=shapes,sender_and_observation_parity=True,
        full_reset_truncation_logging_checked=True,nonnegative_randomized_masses=True,
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('OFFICIAL_HEADLESS_GPU_PREFLIGHT_COMPLETE',shapes,flush=True)


if __name__=='__main__':
    main()
