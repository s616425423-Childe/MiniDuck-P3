"""V29 hardware-fit forward specialist: measured STS3215 response dynamics.

V28 observation/action ABI, command sampling and reward terms are preserved.
The only plant changes are a per-joint target-response lag/rate envelope and
removal of the unverified V28 left-knee contact-resistance special case.
This is a research training patch, not hardware acceptance.
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import sys

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx

# This file is copied to training/classroom_environment.py by prepare_skill.py.
# Resolve the repository root in both its source and installed locations.
ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "experiments/v28/patch/classroom_environment_forward.py").is_file()),
    None,
)
if ROOT is None:
    raise RuntimeError("Cannot locate the V28 forward patch in this repository")

sys.path.insert(0, str(ROOT / "experiments/v28/patch"))
from classroom_environment_forward import ClassroomEnv as V28ClassroomEnv
from stability_priority.environment import mixture_randomize
from heading_transfer import environment as heading


JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# Empirical target->q cross-correlation peaks from the three 2026-12-15 runs:
# [141, 241, 120, 261, 161, 141, 221, 161, 281, 181] ms.
# Tau is initialized at about half the measured phase lag so the 95% settling
# envelope (roughly 3*tau) is consistent with the measured 0.17-0.40 s steps.
# These are effective model parameters, NOT identified internal servo constants.
SERVO_TAU_S = np.asarray(
    [0.071, 0.120, 0.060, 0.130, 0.080,
     0.070, 0.110, 0.080, 0.140, 0.090],
    dtype=np.float32,
)

# Per-joint command slew envelope, rad/s. Based on observed qdot maxima with
# modest headroom; this limits the simulated servo command, not policy actions.
SERVO_VMAX_RAD_S = np.asarray(
    [1.70, 1.60, 2.00, 2.20, 2.00,
     1.60, 1.40, 1.80, 1.90, 1.60],
    dtype=np.float32,
)


class ClassroomEnv(V28ClassroomEnv):
    """V28 task/reward/75->10 interface with V29 actuator dynamics context."""


def classroom_randomize(model, rng):
    # Keep the checked six-plant mixture and normal domain randomization.
    # Do NOT apply V28's unverified 1.5x-gain / left-knee-resistance special case.
    return mixture_randomize(model, rng)


@contextmanager
def servo_dynamics(env):
    """Apply a 500 Hz per-joint first-order servo response inside MJX substeps.

    The actor still observes the last target sent by the 50 Hz sender and the
    measured joint positions, matching the real deployment observation.
    data.ctrl stores the previous filtered actuator target, so no additional
    JAX info/PyTree keys or actor-observation dimensions are introduced.
    """
    original = heading.mjx_env
    dof_ids_np = np.asarray(
        [env.mj_model.joint(name).dofadr[0] for name in JOINT_NAMES],
        dtype=np.int32,
    )
    nominal_friction = jp.asarray(
        np.asarray(env.mj_model.dof_frictionloss)[dof_ids_np],
        dtype=jp.float32,
    )
    dof_ids = jp.asarray(dof_ids_np, dtype=jp.int32)
    tau_base = jp.asarray(SERVO_TAU_S)
    vmax_base = jp.asarray(SERVO_VMAX_RAD_S)
    sim_dt = float(env._config.sim_dt)

    def step(model, data, target, n_substeps):
        force_limit = jp.maximum(
            jp.max(jp.abs(model.actuator_forcerange), axis=1), 1.e-3
        )

        def substep(current, _):
            # Existing per-joint friction randomization creates bounded
            # left/right response variation without a hard-coded side bias.
            friction = model.dof_frictionloss[dof_ids]
            ratio = jp.clip(
                friction / jp.maximum(nominal_friction, 1.e-4), 0.5, 6.0
            )
            friction_scale = jp.clip(jp.sqrt(ratio), 0.85, 1.25)

            # Saturated/high-effort actuators respond more slowly. The MuJoCo
            # force limit itself is unchanged; this only adds command lag.
            load = jp.clip(
                jp.abs(current.actuator_force) / force_limit, 0.0, 1.0
            )
            tau = tau_base * friction_scale * (1.0 + 0.20 * load)
            alpha = 1.0 - jp.exp(-sim_dt / jp.maximum(tau, 1.e-4))

            delta = alpha * (target - current.ctrl)
            vmax = vmax_base / friction_scale
            delta = jp.clip(delta, -vmax * sim_dt, vmax * sim_dt)
            filtered_ctrl = current.ctrl + delta
            next_data = mjx.step(model, current.replace(ctrl=filtered_ctrl))
            return next_data, None

        return jax.lax.scan(substep, data, None, length=n_substeps)[0]

    proxy = SimpleNamespace(State=original.State, step=step)
    with mock.patch.object(heading, "mjx_env", proxy):
        yield
