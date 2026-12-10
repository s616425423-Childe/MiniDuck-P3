"""Existing native metrics and perturbations, copied without gate changes.

Origins and extraction boundaries are recorded in origins.json.
"""

import jax.numpy as jp
import numpy as np

from official_headless.evaluate_headless import (
    contacts, get_heading, gait_statistics, action_statistics, motion_passes_gate)
from official_headless.gait_quality import swing_statistics, style_passes_gate, style_quality
from official_headless.body_stability import stability_statistics

ROOT_BODY = "trunk_assembly"


def sole_vertices(model):
    result = []
    for name in ("left_foot_bottom_tpu", "right_foot_bottom_tpu"):
        geom = model.geom(name).id
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        result.append((geom, model.mesh_vert[start:start + count]))
    return result

def sole_heights(data, vertices):
    return np.array([(points @ data.geom_xmat[geom].reshape(3, 3)[2]
                      + data.geom_xpos[geom, 2]).min() for geom, points in vertices])


def sensor_rotation(angles):
    x, y, z = angles
    cx, cy, cz = jp.cos(x), jp.cos(y), jp.cos(z)
    sx, sy, sz = jp.sin(x), jp.sin(y), jp.sin(z)
    return jp.array([[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
                     [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
                     [-sy, cy * sx, cy * cx]])


COMMANDS = {"forward": [.06, 0., 0.], "backward": [-.06, 0., 0.],
            "left": [0., .08, 0.], "right": [0., -.08, 0.],
            "yaw_left": [0., 0., .35], "yaw_right": [0., 0., -.35]}

PROFILES = ("nominal", "low_friction", "mass_com", "left_weak", "right_weak",
            "latency", "sensor_bias", "push_010", "push_015", "combined")

def scenario(name, seed):
    if name not in PROFILES:
        raise ValueError(name)
    rng = np.random.default_rng(seed)
    result = dict(name=name, seed=int(seed), friction=None, mass_scale=1., added_mass=0.,
                  com_shift=[0., 0., 0.], weak_leg=None, action_delay=0, imu_delay=0,
                  encoder_bias=[0.] * 10, gyro_bias=[0.] * 3, accel_bias=[0.] * 3,
                  heading_drift_rate=0., push_velocity=0., push_sign=1 if seed % 2 else -1)
    if name in ("low_friction", "combined"):
        result["friction"] = .5
    if name in ("mass_com", "combined"):
        result.update(mass_scale=1.1, added_mass=.06, com_shift=[.005, .005 * result["push_sign"], 0.])
    if name in ("left_weak", "right_weak", "combined"):
        result["weak_leg"] = "right" if name == "right_weak" else "left"
    if name in ("latency", "combined"):
        result.update(action_delay=2, imu_delay=1)
    if name in ("sensor_bias", "combined"):
        result.update(encoder_bias=rng.uniform(-.018, .018, 10).tolist(),
                      gyro_bias=rng.uniform(-.04, .04, 3).tolist(),
                      accel_bias=rng.uniform(-.25, .25, 3).tolist(),
                      heading_drift_rate=float(rng.uniform(-.008, .008)))
    if name in ("push_010", "push_015", "combined"):
        result["push_velocity"] = .10 if name == "push_010" else .15
    return result

def apply_plant(model, settings):
    if settings["friction"] is not None:
        # Set both sides of each contact; max-combination must not hide the test.
        for geom in ("floor", "left_foot_bottom_tpu", "right_foot_bottom_tpu"):
            model.geom_friction[model.geom(geom).id, 0] = settings["friction"]
    before = model.body_mass.copy()
    torso = model.body(ROOT_BODY).id
    model.body_mass[:] *= settings["mass_scale"]
    model.body_mass[torso] += settings["added_mass"]
    ratios = np.divide(model.body_mass, before, out=np.ones_like(before), where=before > 0.)
    model.body_inertia[:] *= ratios[:, None]
    model.body_ipos[torso] += settings["com_shift"]
    if settings["weak_leg"]:
        indices = [i for i in range(model.nu) if model.actuator(i).name.startswith(settings["weak_leg"] + "_")]
        model.actuator_gainprm[indices, 0] *= .85
        model.actuator_biasprm[indices, 1] *= .85
        model.actuator_forcerange[indices] *= .88
        dofs = model.jnt_dofadr[model.actuator_trnid[indices, 0]]
        model.dof_frictionloss[dofs] *= 1.3

def delayed(queue, value, frames):
    queue.append(np.array(value, copy=True))
    while len(queue) > frames + 1:
        queue.pop(0)
    return queue[0].copy()

def summarize(rows, name, command, origin, heading, dt, fell, home_gravity=None):
    result = dict(command=name, command_velocity=command, fell=bool(fell), motion_samples=len(rows["xy"]))
    if len(rows["xy"]) > 1:
        a = {key: np.asarray(value) for key, value in rows.items()}
        c, s = np.cos(heading), np.sin(heading)
        path = (a["xy"] - origin) @ np.array([[c, -s], [s, c]])
        yaw = np.unwrap(np.r_[heading, a["yaw"]])[1:] - heading
        direction = np.asarray(command[:2]) / max(np.linalg.norm(command[:2]), .01)
        cross = direction[0] * path[:, 1] - direction[1] * path[:, 0]
        axis = int(np.argmax(np.abs(command)))
        travelled = path[-1, axis] if axis < 2 else yaw[-1]
        seconds = len(a["xy"]) * dt
        result.update(displacement_xy=path[-1].tolist(), progress_ratio=float(travelled / (seconds * command[axis])),
                      measured_axis_velocity=float(travelled / seconds),
                      max_yaw_deviation_deg=float(np.rad2deg(np.max(np.abs(yaw)))),
                      yaw_change_deg=float(np.rad2deg(yaw[-1])), yaw_rms_deg=float(np.rad2deg(np.sqrt(np.mean(yaw ** 2)))),
                      max_cross_track_m=float(np.max(np.abs(cross))), cross_track_rms_m=float(np.sqrt(np.mean(cross ** 2))),
                      turn_translation_radius_m=float(np.max(np.linalg.norm(path, axis=1))),
                      contact_switches=np.count_nonzero(np.diff(a["contact"], axis=0), axis=0).tolist(),
                      peak_sole_clearance=a["height"].max(0).tolist(),
                      joint_tracking_mae_rad=np.abs(a["tracking_error"]).mean(0).tolist(),
                      action_saturation_fraction=(np.abs(a["action"]) >= .95).mean(0).tolist(),
                      low_clearance_moving_foot_fraction=a["scuff"].mean(0).tolist(),
                      expected_swing_scuff_fraction=(np.sum(a["scuff"] & a["expected_swing"], axis=0)
                                                    / np.maximum(a["expected_swing"].sum(0), 1)).tolist())
        result.update(gait_statistics(a["contact"], a["height"], dt))
        result.update(swing_statistics(a["contact"], a["height"], dt, a["foot_position"]))
        result.update(action_statistics(a["action"], dt))
        if home_gravity is not None:
            result.update(stability_statistics(a["gyro"], a["gravity"], a["vertical_velocity"], home_gravity))
    result["motion_passed"] = motion_passes_gate(result)
    result["style_passed"] = style_passes_gate(result)
    result["style_quality"] = style_quality(result)
    result["in_place_turn_passed"] = (not name.startswith("yaw_")
                                       or result.get("turn_translation_radius_m", float("inf")) <= .08)
    result["task_passed"] = result["motion_passed"] and result["in_place_turn_passed"]
    result["gait_acceptance_passed"] = result["task_passed"] and result["style_passed"]
    return result

def aggregate(results):
    groups = {}
    for name in COMMANDS:
        cases = [r for r in results if r["command"] == name]
        if not cases:
            continue
        groups[name] = dict(cases=len(cases), falls=sum(r["fell"] for r in cases),
                           motion_passes=sum(r["motion_passed"] for r in cases),
                           task_passes=sum(r["task_passed"] for r in cases),
                           gait_acceptance_passes=sum(r["gait_acceptance_passed"] for r in cases),
                           style_passes=sum(r["style_passed"] for r in cases),
                           worst_style_quality=min(r["style_quality"] for r in cases),
                           failed_profiles=sorted({r["profile"] for r in cases if not r["motion_passed"]}))
    return groups


def sole_long_axes(vertices, rotations, heading):
    forward = np.array([np.cos(heading), np.sin(heading), 0.])
    axes = []
    for (_, points), rotation in zip(vertices, rotations, strict=True):
        _, vectors = np.linalg.eigh(np.cov(np.asarray(points).T))
        axis = vectors[:, -1]
        if np.dot(rotation @ axis, forward) < 0.:
            axis = -axis
        axes.append(axis)
    return np.asarray(axes)

def foot_heading_and_width(rotations, positions, axes, heading):
    toe = np.einsum("fij,fj->fi", rotations, axes)
    relative = np.arctan2(toe[:, 1], toe[:, 0]) - heading
    relative = np.arctan2(np.sin(relative), np.cos(relative))
    lateral = np.array([-np.sin(heading), np.cos(heading)])
    width = float((positions[0, :2] - positions[1, :2]) @ lateral)
    return relative, width

def foot_alignment_statistics(relative_yaw, contact, widths):
    yaw, contact, widths = np.asarray(relative_yaw), np.asarray(contact, bool), np.asarray(widths)
    if not len(widths):
        return {}
    stance_heading, inward_p95 = [], []
    for foot, inward_sign in ((0, -1.), (1, 1.)):
        samples = np.degrees(yaw[contact[:, foot], foot])
        stance_heading.append(float(np.median(samples)) if len(samples) else None)
        inward_p95.append(float(np.percentile(np.maximum(inward_sign * samples, 0.), 95))
                           if len(samples) else None)
    both = np.all(contact, axis=1)
    return dict(stance_foot_heading_median_deg=stance_heading,
                stance_toe_inward_p95_deg=inward_p95,
                foot_center_width_p10_m=float(np.percentile(widths, 10)),
                foot_center_width_min_m=float(np.min(widths)),
                crossed_foot_center_fraction=float(np.mean(widths < 0.)),
                double_support_width_min_m=float(np.min(widths[both])) if np.any(both) else None,
                foot_alignment_note="Headings use the collision-sole long axis, signed toward home forward; "
                                    "positive inward is rightward for the left foot and leftward for the right foot. "
                                    "Center spacing does not itself prove mesh collision or safe physical clearance.")

