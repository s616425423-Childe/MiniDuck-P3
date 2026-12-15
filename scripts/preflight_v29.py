#!/usr/bin/env python3
"""Compile and execute a two-step V29 MJX servo-dynamics smoke test; no PPO training."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path[:0] = [str(ROOT / p) for p in ("vendor", "training", "tools")]

import jax
import jax.numpy as jp
import numpy as np
from classroom_environment import ClassroomEnv, servo_dynamics


def main():
    env = ClassroomEnv()
    state = env.reset(jax.random.PRNGKey(20261215))
    with servo_dynamics(env):
        for _ in range(2):
            state = env.step(state, jp.zeros((10,), dtype=jp.float32))
            jax.block_until_ready(state.reward)

    actor = np.asarray(state.obs["state"])
    qpos = np.asarray(state.data.qpos)
    reward = float(np.asarray(state.reward))
    if actor.shape != (75,):
        raise SystemExit(f"BAD ACTOR SHAPE: {actor.shape}")
    if not np.isfinite(actor).all() or not np.isfinite(qpos).all() or not np.isfinite(reward):
        raise SystemExit("NONFINITE V29 PREFLIGHT STATE")
    print("V29_PREFLIGHT_OK")
    print("devices:", [str(device) for device in jax.devices()])
    print("actor_observation:", actor.shape, "action:", env.action_size)
    print("reward:", reward, "sim_dt:", env._config.sim_dt, "ctrl_dt:", env._config.ctrl_dt)


if __name__ == "__main__":
    main()
