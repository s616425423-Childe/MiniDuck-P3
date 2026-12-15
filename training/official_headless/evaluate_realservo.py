"""V29 servo-lag diagnostic gate. No serial, GPIO, or robot access."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.agents.ppo import checkpoint
from .paths import MODEL
SCHEMA = 'miniduck_mujoco_headless_75_heading'
LEGACY_SCHEMA = 'official_headless_73'
from . import gait_quality
from .body_stability import stability_statistics
from .gait_quality import (swing_statistics, style_passes_gate, style_quality,
                           STYLE_DIRECTIONS, STYLE_GATE_VERSION, stride_balance)

# V29 hardware-log-derived effective servo model. Keep synchronized with
# experiments/v29/patch/classroom_environment_realservo.py.
SERVO_TAU_S = np.asarray(
    [0.071, 0.120, 0.060, 0.130, 0.080,
     0.070, 0.110, 0.080, 0.140, 0.090], dtype=np.float64
)
SERVO_VMAX_RAD_S = np.asarray(
    [1.70, 1.60, 2.00, 2.20, 2.00,
     1.60, 1.40, 1.80, 1.90, 1.60], dtype=np.float64
)


def contacts(model, data):
    floor = model.geom("floor").id
    feet = [model.geom(name).id for name in ["left_foot_bottom_tpu", "right_foot_bottom_tpu"]]
    return np.array([any(c.dist <= 0 and set(c.geom) == {floor, foot} for c in data.contact) for foot in feet], dtype=np.float32)


def get_heading(model, data):
    rotation = data.site_xmat[model.site("imu").id].reshape(3, 3)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def observation(model, data, contract, command, actions, targets, phase, reference_heading=None):
    obs = np.concatenate([
        data.sensor("gyro").data, data.sensor("accelerometer").data, command,
        data.qpos[7:] - contract["default_joint_positions"], data.qvel[6:] * contract["dof_vel_scale"],
        *actions, targets, contacts(model, data),
        [np.cos(2 * np.pi * phase / contract["phase_period_steps"]), np.sin(2 * np.pi * phase / contract["phase_period_steps"])]
    ]).astype(np.float32)
    if contract.get("schema") == SCHEMA:
        if reference_heading is None:
            raise ValueError("Heading-aware policy requires a latched IMU heading")
        translating = np.linalg.norm(command[:2]) > .01 and abs(command[2]) < .01
        error = get_heading(model, data) - reference_heading if translating else 0.
        obs = np.concatenate([obs, [np.sin(error), np.cos(error)]]).astype(np.float32)
    return obs


def targets_from_action(action, previous, contract):
    target = np.asarray(contract["default_joint_positions"]) + contract["action_scale"] * np.clip(action, -1., 1.)
    delta = contract["max_motor_velocity"] * contract["dt"]
    target = np.clip(target, previous - delta, previous + delta)
    limits = np.asarray(contract["joint_limits"])
    return np.clip(target, limits[:, 0], limits[:, 1])


def action_statistics(actions, dt=.02):
    actions = np.asarray(actions)
    if len(actions) < 3:
        return {"action_delta_rms": 0., "action_high_frequency_fraction": 0.}
    power = np.abs(np.fft.rfft(actions - actions.mean(0), axis=0)) ** 2
    high = np.fft.rfftfreq(len(actions), dt) >= 10.
    return {"action_delta_rms": float(np.sqrt(np.mean(np.diff(actions, axis=0) ** 2))),
            "action_high_frequency_fraction": float(power[high].sum() / max(power.sum(), 1e-12))}


def gait_statistics(foot_contacts, clearances=None, dt=.02):
    contacts_array = np.asarray(foot_contacts, dtype=bool)
    touchdowns = (~contacts_array[:-1]) & contacts_array[1:]
    order = [int(np.flatnonzero(event)[0]) for event in touchdowns if np.count_nonzero(event) == 1]
    result = {"alternating_touchdowns": int(np.count_nonzero(np.diff(order))),
              "simultaneous_air_fraction": float(np.mean(~np.any(contacts_array, axis=1)))}
    counts, duration, peak, qualified_order = np.zeros(2, dtype=int), np.zeros(2), np.zeros(2), []
    if clearances is not None:
        for contact, height in zip(contacts_array, clearances):
            landed = []
            for foot in range(2):
                if not contact[foot]:
                    duration[foot] += dt
                    peak[foot] = max(peak[foot], height[foot])
                else:
                    if duration[foot] >= .08 - 1e-9 and peak[foot] >= .006:
                        counts[foot] += 1
                        landed.append(foot)
                    duration[foot], peak[foot] = 0., 0.
            if len(landed) == 1:
                qualified_order.append(landed[0])
    result.update(verified_touchdowns=counts.tolist(),
                  verified_alternations=int(np.count_nonzero(np.diff(qualified_order))))
    return result


def motion_passes_gate(result):
    """A screening gate, not hardware certification; standing must always fail."""
    if result["command"] not in {"forward", "backward", "left", "right", "yaw_left", "yaw_right"}:
        raise ValueError(f"Unknown evaluated command: {result['command']}")
    return (not result["fell"] and .25 <= result.get("progress_ratio", 0.) <= 1.75
            and min(result.get("contact_switches", [0, 0])) >= 4
            and min(result.get("peak_sole_clearance", [0., 0.])) >= .006
            and result.get("alternating_touchdowns", 0) >= 3
            and min(result.get("verified_touchdowns", [0, 0])) >= 2
            and result.get("verified_alternations", 0) >= 3
            and result.get("action_delta_rms", float("inf")) <= .25
            and result.get("simultaneous_air_fraction", 1.) <= .15
            and (result["command"].startswith("yaw_")
                 or (result.get("max_yaw_deviation_deg", 180.) <= 15.
                     and result.get("max_cross_track_m", float("inf")) <= .05)))


def evaluate(checkpoint_path, seconds=6.0, speeds=(.06, .08, .35), initial_phase=0, servo_lag_scale=1.0):
    if seconds <= 0 or len(speeds) != 3 or not np.isfinite(speeds).all() or min(speeds) <= 0:
        raise ValueError("Evaluation needs a positive duration and three finite positive command speeds")
    if not np.isfinite(servo_lag_scale) or not 0.5 <= servo_lag_scale <= 2.0:
        raise ValueError("servo_lag_scale must be in [0.5, 2.0]")
    checkpoint_path = Path(checkpoint_path).resolve()
    run = checkpoint_path.parent.parent
    contract = json.loads((run / "policy_contract.json").read_text())
    if contract["schema"] not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("Wrong observer contract")
    infer = jax.jit(checkpoint.load_policy(checkpoint_path, deterministic=True))
    key = jax.random.PRNGKey(0)
    scene = MODEL
    results = []
    x, y, yaw_speed = speeds
    commands = {"forward": [x,0,0], "backward": [-x,0,0], "left": [0,y,0],
                "right": [0,-y,0], "yaw_left": [0,0,yaw_speed], "yaw_right": [0,0,-yaw_speed]}
    for friction in (.6, 1.0):
        for name, command in commands.items():
            model = mujoco.MjModel.from_xml_path(str(scene))
            model.opt.timestep = .002
            model.geom_friction[model.geom("floor").id, 0] = friction
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            history = [np.zeros(10, dtype=np.float32) for _ in range(3)]
            target = np.array(contract["default_joint_positions"])
            phase = initial_phase % contract["phase_period_steps"]
            rows = []
            sole_vertices = []
            for foot_name in ("left_foot_bottom_tpu", "right_foot_bottom_tpu"):
                geom = model.geom(foot_name).id
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                sole_vertices.append((geom, model.mesh_vert[start:start + count]))
            clearances = []
            foot_positions = []
            actions = []
            body_gyros, body_gravities, body_vertical_velocities = [], [], []
            did_fall = False
            reference_heading = get_heading(model, data)
            reference_xy = data.qpos[:2].copy()
            home_gravity = -data.site_xmat[model.site("imu").id].reshape(3, 3)[2].copy()
            for step in range(int((seconds + 1.) / contract["dt"])):
                cmd = np.zeros(3) if step < 50 else np.array(command)
                if step == 50:
                    reference_heading = get_heading(model, data)
                    reference_xy = data.qpos[:2].copy()
                obs = observation(model, data, contract, cmd, history, target, phase, reference_heading)
                if step == 0 and contract['schema'] == LEGACY_SCHEMA:
                    obs[-2:] = 0.
                action, _ = infer({"state": jp.asarray(obs)}, key)
                action = np.asarray(action)
                if not np.isfinite(action).all() or np.max(np.abs(action)) > 1.00001:
                    raise FloatingPointError("Nonfinite or unbounded actor output")
                target = targets_from_action(action, target, contract)
                # Integrate the inner servo target response at the 500 Hz
                # physics rate while the policy/sender updates at 50 Hz.
                for _ in range(10):
                    effort = np.abs(data.actuator_force)
                    force_limit = np.maximum(
                        np.max(np.abs(model.actuator_forcerange), axis=1), 1.e-3
                    )
                    load = np.clip(effort / force_limit, 0.0, 1.0)
                    tau = SERVO_TAU_S * servo_lag_scale * (1.0 + 0.20 * load)
                    alpha = 1.0 - np.exp(-model.opt.timestep / np.maximum(tau, 1.e-4))
                    delta = alpha * (target - data.ctrl)
                    delta = np.clip(
                        delta,
                        -SERVO_VMAX_RAD_S * model.opt.timestep,
                        SERVO_VMAX_RAD_S * model.opt.timestep,
                    )
                    data.ctrl[:] = data.ctrl + delta
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                history = [action, history[0], history[1]]
                phase = (phase + 1) % contract["phase_period_steps"]
                rot = data.site_xmat[model.site("imu").id].reshape(3,3)
                yaw = np.arctan2(rot[1,0], rot[0,0])
                if not np.isfinite(data.qpos).all() or rot[2,2] < .5:
                    did_fall = True
                if step >= 50:
                    actions.append(action)
                    body_gyros.append(data.sensor("gyro").data.copy())
                    body_gravities.append(-rot[2].copy())
                    body_vertical_velocities.append(float(data.qvel[2]))
                    rows.append([data.qpos[0], data.qpos[1], yaw, *contacts(model,data)])
                    clearances.append([float(np.min(vertices @ data.geom_xmat[geom].reshape(3, 3)[2]
                                                     + data.geom_xpos[geom, 2]))
                                       for geom, vertices in sole_vertices])
                    foot_positions.append([data.geom_xpos[geom].copy() for geom, _ in sole_vertices])
                if did_fall:
                    break
            rows = np.asarray(rows)
            result = {"command": name, "command_velocity": command, "friction": friction,
                      "servo_lag_scale": float(servo_lag_scale),
                      "fell": did_fall, "motion_samples": len(rows)}
            if len(rows) > 1:
                yaw = np.unwrap(rows[:,2])
                displacement = rows[-1,:2] - reference_xy
                initial = reference_heading
                heading_displacement = [np.cos(initial)*displacement[0]+np.sin(initial)*displacement[1],
                                        -np.sin(initial)*displacement[0]+np.cos(initial)*displacement[1]]
                yaw = np.unwrap(np.r_[reference_heading, rows[:, 2]])[1:] - reference_heading
                result.update(displacement_xy=heading_displacement, yaw_change_deg=float(np.rad2deg(yaw[-1])),
                              max_yaw_deviation_deg=float(np.rad2deg(np.max(np.abs(yaw)))),
                              yaw_rms_deg=float(np.rad2deg(np.sqrt(np.mean(yaw ** 2)))),
                              contact_switches=np.count_nonzero(np.diff(rows[:,3:5], axis=0),axis=0).tolist())
                delta = rows[:, :2] - reference_xy
                path_xy = delta @ np.array([[np.cos(initial), -np.sin(initial)],
                                            [np.sin(initial), np.cos(initial)]])
                direction = np.asarray(command[:2]) / max(np.linalg.norm(command[:2]), .01)
                cross = direction[0] * path_xy[:, 1] - direction[1] * path_xy[:, 0]
                result.update(max_cross_track_m=float(np.max(np.abs(cross))),
                              cross_track_rms_m=float(np.sqrt(np.mean(cross ** 2))),
                              turn_translation_radius_m=float(np.max(np.linalg.norm(path_xy, axis=1))))
                duration = len(rows) * contract["dt"]
                axis = int(np.argmax(np.abs(command)))
                travelled = heading_displacement[axis] if axis < 2 else yaw[-1]
                result.update(progress_ratio=float(travelled / (command[axis] * duration)),
                              measured_axis_velocity=float(travelled / duration),
                              peak_sole_clearance=np.max(clearances, axis=0).tolist(),
                              mean_contact_fraction=rows[:, 3:5].mean(axis=0).tolist())
                result.update(gait_statistics(rows[:, 3:5], clearances, contract["dt"]))
                result.update(swing_statistics(rows[:, 3:5], clearances, contract["dt"], np.asarray(foot_positions)))
                result.update(action_statistics(actions, contract["dt"]))
                result.update(stability_statistics(body_gyros, body_gravities, body_vertical_velocities, home_gravity))
            result["motion_passed"] = motion_passes_gate(result)
            result["style_applicable"] = name in STYLE_DIRECTIONS
            result["style_passed"] = style_passes_gate(result)
            result["style_quality"] = style_quality(result) if name in STYLE_DIRECTIONS else None
            result["stride_balance_ratio"] = stride_balance(result)
            result["in_place_turn_passed"] = (not name.startswith("yaw_")
                                              or result.get("turn_translation_radius_m", float("inf")) <= .08)
            result["task_passed"] = result["motion_passed"] and result["in_place_turn_passed"]
            result["gait_acceptance_passed"] = result["task_passed"] and result["style_passed"]
            results.append(result)
            print(json.dumps(result), flush=True)
    return {"checkpoint": str(checkpoint_path), "seconds_per_motion": seconds,
            "command_speeds": list(speeds), "initial_phase": initial_phase,
            "servo_dynamics": {"model": "per-joint first-order target lag plus command slew limit",
                               "lag_scale": float(servo_lag_scale),
                               "tau_s": SERVO_TAU_S.tolist(),
                               "vmax_rad_s": SERVO_VMAX_RAD_S.tolist()},
            "results": results,
            "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "gait_quality_sha256": hashlib.sha256(Path(gait_quality.__file__).read_bytes()).hexdigest(),
            "style_gate_version": STYLE_GATE_VERSION,
            "style_case_count": sum(r["style_applicable"] for r in results),
            "style_gate_passed": all(r["style_passed"] for r in results),
            "motion_gate_passed": all(r["motion_passed"] for r in results),
            "task_gate_passed": all(r["task_passed"] for r in results),
            "gait_acceptance_gate_passed": all(r["gait_acceptance_passed"] for r in results),
            "passed_directions": sorted({r["command"] for r in results if r["motion_passed"]}),
            "hardware_accepted": False, "note": "Nominal native-MuJoCo screening, not a hardware acceptance test"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--speeds", type=float, nargs=3, default=(.06, .08, .35), metavar=("X", "Y", "YAW"))
    parser.add_argument("--initial-phase", type=int, default=0)
    parser.add_argument("--servo-lag-scale", type=float, default=1.0,
                        help="Scale the measured per-joint servo lag (0.5 to 2.0)")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.seconds, args.speeds,
                      args.initial_phase, args.servo_lag_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
