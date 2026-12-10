"""Pure75/40 feature anchors and delayed-target sender; never hardware I/O.

Heading algebra follows the protected heading_tracking.py contract. Delay is
applied after sender slew/joint limits,not before sender target construction.
"""

import jax.numpy as jp


def command_mode(command):
    axis = jp.argmax(jp.abs(command))
    return jp.where(jp.max(jp.abs(command)) > .01,
        (axis+1)*jp.sign(command[axis]), 0).astype(jp.int32)


def heading_features(command, heading, reference):
    translating = (jp.linalg.norm(command[:2]) > .01) & (jp.abs(command[2]) < .01)
    difference = heading-reference
    error = jp.where(translating, jp.arctan2(jp.sin(difference), jp.cos(difference)), 0.)
    return jp.array([jp.sin(error), jp.cos(error)])


def cross_track(command, xy, origin, heading):
    delta = xy-origin
    c, s = jp.cos(heading), jp.sin(heading)
    local = jp.array([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]])
    direction = command[:2]/jp.maximum(jp.linalg.norm(command[:2]), .01)
    translating = (jp.linalg.norm(command[:2]) > .01) & (jp.abs(command[2]) < .01)
    return (direction[0]*local[1]-direction[1]*local[0])*translating


def target_queue_step(action, previous_sent, queue, delay_frames, home, limits):
    requested = home+.25*jp.clip(action, -1., 1.)
    sent = jp.clip(requested, previous_sent-5.24*.02, previous_sent+5.24*.02)
    sent = jp.clip(sent, limits[:, 0], limits[:, 1])
    queue = jp.roll(queue, 1, axis=0).at[0].set(sent)
    return sent, queue[delay_frames], queue


def sole_heights(data, vertices, geometry_ids, partitions, floor_id):
    heights = jp.sum(data.geom_xmat[geometry_ids, 2, :]*vertices, axis=1)
    heights += data.geom_xpos[geometry_ids, 2]-data.geom_xpos[floor_id, 2]
    return jp.stack([jp.min(heights[indices]) for indices in partitions])
