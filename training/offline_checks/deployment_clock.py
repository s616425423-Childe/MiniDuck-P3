"""Explicit73/75 deployment-clock comparison; no robot I/O.

The source kernel is copied from deployment_gait_probe.py. Only73 initial
phase features and73 collision-sole grounding differ; thresholds do not.
"""

import jax.numpy as jp
import mujoco
import numpy as np
from official_headless.paths import MODEL as SCENE
from .native_components import (
    apply_plant, contacts, get_heading, sole_heights, sole_vertices, sensor_rotation,
    sole_long_axes, foot_heading_and_width, foot_alignment_statistics, delayed, summarize)


class DeploymentClock:
    """The keyboard loop's idle/start/history semantics, with injected inference."""

    def __init__(self, policy, infer, initial_phase=0):
        self.policy, self.infer = policy, infer
        self.initial_phase = initial_phase % policy.contract["phase_period_steps"]
        self.active = False
        self.inference_calls = 0
        self.motion_start_phases = []

    def step(self, gyro, accel, command, q, dq, foot_contacts, heading):
        active = bool(np.max(np.abs(command)) > .01)
        if active != self.active:
            target = self.policy.targets.copy()
            self.policy.reset()
            self.policy.targets = target
            if active:
                self.policy.phase = self.initial_phase
                self.motion_start_phases.append(self.policy.phase)
        self.active = active
        obs = self.policy.build(gyro, accel, command, q, dq, foot_contacts, heading=heading)
        action = np.asarray(self.infer(obs), dtype=np.float32) if active else np.zeros(10, np.float32)
        if action.shape != (10,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.00001:
            raise FloatingPointError("Invalid bounded actor output")
        target = self.policy.target(action)
        if active:
            self.inference_calls += 1
            self.policy.commit(action, target)
        else:
            self.policy.targets = target.copy()
        return obs, action, target

def run_case(infer, contract, adapter, name, settings, seconds=6., initial_phase=0,
             speeds=(.06, .08, .35), heading_source="integrated", contact_delay=0,
             contact_mask=None, friction=None, imu_mount_deg=(0., 0., 0.),
             joint_reference_bias=(0.,) * 10):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = .002
    apply_plant(model, settings)
    addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    model.qpos0[addresses] += np.asarray(joint_reference_bias)
    if friction is not None and settings["friction"] is None:
        model.geom_friction[model.geom("floor").id, 0] = friction
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    vertices = sole_vertices(model)
    if contract["schema"] == "official_headless_73":
        data.qpos[2] += .0005 - np.min(sole_heights(data, vertices))
        mujoco.mj_forward(model, data)
    if np.any(joint_reference_bias):
        data.qpos[2] += .0015 - np.min(sole_heights(data, vertices))
        mujoco.mj_forward(model, data)
    controller = DeploymentClock(adapter(contract), infer, initial_phase)
    tracker = adapter(contract)
    mount = np.asarray(sensor_rotation(jp.asarray(np.deg2rad(imu_mount_deg))))
    imu = model.site("imu").id
    rotation = data.site_xmat[imu].reshape(3, 3)
    tracker.update_heading(mount @ data.sensor("gyro").data, mount @ (9.81 * rotation[2]), 0.)
    ids = [geom for geom, _ in vertices]
    home_gravity = -rotation[2].copy()
    origin, heading = data.qpos[:2].copy(), get_heading(model, data)
    foot_axes = sole_long_axes(vertices, data.geom_xmat[ids].reshape(2, 3, 3), heading)
    x, y, yaw = speeds
    command = dict(forward=[x, 0., 0.], backward=[-x, 0., 0.], left=[0., y, 0.],
                   right=[0., -y, 0.], yaw_left=[0., 0., yaw], yaw_right=[0., 0., -yaw])[name]
    rows = {key: [] for key in ("xy", "yaw", "height", "contact", "action", "tracking_error",
                               "scuff", "expected_swing", "foot_position", "gyro", "gravity",
                               "vertical_velocity", "foot_heading", "foot_center_width")}
    target_queue = [controller.policy.default.copy() for _ in range(settings["action_delay"])]
    imu_queue, contact_queue = [], []
    warmup = round(1. / contract["dt"])
    idle_frames = motion_frames = contact_differences = 0
    idle_frozen, fell, failure = True, False, None
    heading_errors = []
    start_attitude = None
    relative_reference = tracker.heading
    for tick in range(warmup + round(seconds / contract["dt"])):
        moving_tick = tick - warmup
        active = moving_tick >= 0
        cmd = np.asarray(command) if active else np.zeros(3)
        if moving_tick == 0:
            heading, origin = get_heading(model, data), data.qpos[:2].copy()
            relative_reference = tracker.heading
            true_gravity = data.site_xmat[imu].reshape(3, 3)[2]
            seen_gravity = mount @ true_gravity
            start_attitude = dict(
                true_pitch_deg=float(np.degrees(np.arctan2(-true_gravity[0], np.hypot(*true_gravity[1:])))),
                observed_pitch_deg=float(np.degrees(np.arctan2(-seen_gravity[0], np.hypot(*seen_gravity[1:])))),
                true_roll_deg=float(np.degrees(np.arctan2(true_gravity[1], true_gravity[2]))),
                observed_roll_deg=float(np.degrees(np.arctan2(seen_gravity[1], seen_gravity[2]))))
        true_contacts = contacts(model, data)
        observed_contacts = delayed(contact_queue, true_contacts, contact_delay)
        if contact_mask is not None:
            observed_contacts[contact_mask] = 0.
        signals = delayed(imu_queue, np.r_[data.sensor("gyro").data,
                                           data.sensor("accelerometer").data], settings["imu_delay"])
        signals[:3] = mount @ signals[:3] + settings["gyro_bias"]
        signals[3:] = mount @ signals[3:] + settings["accel_bias"]
        observed_heading = get_heading(model, data) if heading_source == "exact" else tracker.heading
        if active:
            observed_heading += np.clip(moving_tick * contract["dt"] * settings["heading_drift_rate"], -.1, .1)
        try:
            obs, action, target = controller.step(
                signals[:3], signals[3:], cmd, data.qpos[7:] + settings["encoder_bias"],
                data.qvel[6:], observed_contacts, observed_heading)
        except (ValueError, FloatingPointError) as error:
            fell, failure = True, f"{type(error).__name__}: {error}"
            break
        if active:
            motion_frames += 1
            contact_differences += int(np.count_nonzero(observed_contacts != true_contacts))
        else:
            idle_frames += 1
            idle_frozen &= bool(np.all(action == 0.) and np.all(obs[29:59] == 0.)
                                and np.allclose(obs[71:73], contract.get("initial_phase_features", [1., 0.])))
        data.ctrl[:] = delayed(target_queue, target, settings["action_delay"])
        if moving_tick in (round(2. / contract["dt"]), round(4. / contract["dt"])):
            sign = settings["push_sign"] * (1 if moving_tick == round(2. / contract["dt"]) else -1)
            data.qvel[:2] += sign * settings["push_velocity"] * np.array([-np.sin(heading), np.cos(heading)])
        before = data.geom_xpos[ids].copy()
        for sample in range(round(contract["dt"] / .01)):
            for _ in range(round(.01 / model.opt.timestep)):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            rotation = data.site_xmat[imu].reshape(3, 3)
            if heading_source == "integrated":
                try:
                    tracker.update_heading(mount @ data.sensor("gyro").data + settings["gyro_bias"],
                                           mount @ (9.81 * rotation[2]),
                                           tick * contract["dt"] + (sample + 1) * .01)
                except ValueError as error:
                    failure = f"{type(error).__name__}: {error}"
        finite = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        fell = bool(not finite or rotation[2, 2] < .5 or failure is not None)
        if not finite:
            break
        if active:
            height = sole_heights(data, vertices)
            foot_heading, foot_width = foot_heading_and_width(
                data.geom_xmat[ids].reshape(2, 3, 3), data.geom_xpos[ids], foot_axes, get_heading(model, data))
            speed = np.linalg.norm((data.geom_xpos[ids, :2] - before[:, :2]) / contract["dt"], axis=1)
            values = dict(xy=data.qpos[:2], yaw=get_heading(model, data), height=height,
                          contact=contacts(model, data), action=action,
                          tracking_error=target - data.qpos[7:], scuff=(height < .003) & (speed > .04),
                          expected_swing=np.sin(2 * np.pi * controller.policy.phase / contract["phase_period_steps"]
                                                + np.array([0., np.pi])) > .6,
                          foot_position=data.geom_xpos[ids], gyro=data.sensor("gyro").data,
                          gravity=-rotation[2], vertical_velocity=data.qvel[2],
                          foot_heading=foot_heading, foot_center_width=foot_width)
            for key, value in values.items():
                rows[key].append(np.array(value, copy=True))
            if heading_source == "integrated":
                error = tracker.heading - relative_reference - (get_heading(model, data) - heading)
                heading_errors.append(float(np.arctan2(np.sin(error), np.cos(error))))
        if fell:
            break
    result = summarize(rows, name, command, origin, heading, contract["dt"], fell, home_gravity)
    result.update(foot_alignment_statistics(rows["foot_heading"], rows["contact"], rows["foot_center_width"]))
    result.update(idle_frames=idle_frames, idle_actor_history_phase_frozen=idle_frozen,
                  inference_calls=controller.inference_calls, motion_frames=motion_frames,
                  initial_phase=initial_phase, actual_motion_start_phases=controller.motion_start_phases,
                  runtime_error=failure, contact_observation_delay_frames=contact_delay,
                  masked_contact=contact_mask, contact_observation_mismatch_fraction=(
                      contact_differences / max(2 * motion_frames, 1)), heading_source=heading_source,
                  imu_mount_deg=list(imu_mount_deg), motion_start_attitude=start_attitude,
                  synthetic_joint_reference_bias_rad=list(joint_reference_bias),
                  max_integrated_heading_error_deg=float(np.rad2deg(max(map(abs, heading_errors), default=0.))))
    result["runtime_clock_passed"] = bool(idle_frames == warmup and idle_frozen
        and controller.inference_calls == motion_frames
        and controller.motion_start_phases == [initial_phase % contract["phase_period_steps"]])
    return result

