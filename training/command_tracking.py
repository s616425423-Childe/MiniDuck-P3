"""Proposed cycle-mean command tracking; not installed in an environment yet.

Keep two existing tracking terms. Nonzero requested motion has zero stationary
baseline,without the old0.1m/s lateral plateau. Average one physical gait cycle
so alternating support sway is not confused with persistent cross-axis drift.
"""

import jax.numpy as jp


def update_velocity_window(history, count, heading_twist):
    """Fresh resets use count0; padded zeros never dilute initial velocities."""
    history = jp.roll(history, 1, axis=0).at[0].set(heading_twist[jp.array([0, 1, 5])])
    count = jp.minimum(count+1, history.shape[0])
    mean = jp.sum(history, axis=0)/jp.maximum(count, 1)
    return history, count, mean


def stationary_normalized(command, measured, sigma):
    error = jp.sum(jp.square(command-measured))
    raw = jp.exp(-error/sigma)
    baseline = jp.exp(-jp.sum(jp.square(command))/sigma)
    moving = jp.linalg.norm(jp.atleast_1d(command)) > .01
    score = (raw-baseline)/jp.maximum(1.-baseline, 1e-6)
    return jp.where(moving, jp.clip(score, -1., 1.), raw)


def tracking_scores(command, mean_velocity, sigma=.01):
    linear = stationary_normalized(command[:2], mean_velocity[:2], sigma)
    # Preserve the original width near zero yaw; prevent vanishing turn credit
    # at large commands by allowing a half-command relative error scale.
    yaw_sigma = jp.maximum(sigma, (.5*jp.abs(command[2]))**2)
    yaw = stationary_normalized(command[2], mean_velocity[2], yaw_sigma)
    return linear, yaw
