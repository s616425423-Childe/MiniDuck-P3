"""Explicit velocity bases for a floating MuJoCo root.

Free-joint translation is world-frame; free-joint rotation is body-local.
Reference-generator world velocities describe its canonical heading, not an
arbitrary random heading drawn by the training reset. This module changes no
environment by itself.
"""

import jax.numpy as jp
from mujoco.mjx._src import math


def heading_relative_twist(quaternion, free_velocity):
    forward = math.rotate(jp.array([1., 0., 0.]), quaternion)
    yaw = jp.arctan2(forward[1], forward[0])
    inverse_yaw = jp.array([jp.cos(yaw/2), 0., 0., -jp.sin(yaw/2)])
    world_angular = math.rotate(free_velocity[3:6], quaternion)
    return jp.concatenate([math.rotate(free_velocity[:3], inverse_yaw),
        math.rotate(world_angular, inverse_yaw)])


def canonical_world_to_free(quaternion, world_twist):
    return jp.concatenate([world_twist[:3],
        math.rotate(world_twist[3:6], math.quat_inv(quaternion))])
