"""Preserve phase/contact references without an unbounded attempt tax."""

import jax.numpy as jp


def joint_reference(frame):
    return jp.concatenate([frame[:5], frame[11:16]])


def pose_replacement(command, joints, reference_frame):
    squared = jp.sum(jp.square(joints-joint_reference(reference_frame)))
    old = -15.*squared
    new = jp.exp(-15.*squared)
    active = jp.linalg.norm(command[:3]) > .01
    return jp.where(active, new-old, 0.), old, new


def bounded_pose_contact(command, joints, reference_frame, contact):
    pose = jp.exp(-15.*jp.sum(jp.square(joints-joint_reference(reference_frame))))
    phase_contact = jp.mean(contact == (reference_frame[32:34] > .5))
    return jp.where(jp.linalg.norm(command[:3]) > .01, .5*pose+.5*phase_contact, 0.)


def translation_heading_tracking(command, heading_error, original_yaw_score, width=jp.pi/18):
    translating = (jp.linalg.norm(command[:2]) > .01) & (jp.abs(command[2]) < .01)
    error = jp.arctan2(jp.sin(heading_error), jp.cos(heading_error))
    return jp.where(translating, jp.exp(-jp.square(error/width)), original_yaw_score)


def axis_tracking(command, measured, minimum_width=.03, relative_width=.5):
    command, measured = command[:2], measured[:2]
    widths = jp.maximum(relative_width*jp.abs(command), minimum_width)
    raw = jp.exp(-jp.sum(jp.square((command-measured)/widths)))
    stationary = jp.exp(-jp.sum(jp.square(command/widths)))
    active = jp.linalg.norm(command) > .01
    return jp.where(active, jp.clip((raw-stationary)/jp.maximum(1.-stationary, 1e-6), -1., 1.), raw)
