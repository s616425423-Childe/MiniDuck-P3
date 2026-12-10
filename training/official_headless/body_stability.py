"""Soft trunk costs in the gravity frame, preserving commanded yaw and leg swing."""

import jax.numpy as jp
import numpy as np


def tilt_velocity(gyro, gravity):
    unit = gravity / jp.maximum(jp.linalg.norm(gravity), 1e-6)
    return gyro - jp.dot(gyro, unit) * unit


def interval_tilt_rate_squared(previous, current, dt):
    before = previous / jp.maximum(jp.linalg.norm(previous), 1e-6)
    after = current / jp.maximum(jp.linalg.norm(current), 1e-6)
    return jp.sum(jp.square((after - before) / dt))


def roll_state(gyro, gravity, home_gravity):
    up = -gravity / jp.maximum(jp.linalg.norm(gravity), 1e-6)
    home = -home_gravity / jp.maximum(jp.linalg.norm(home_gravity), 1e-6)
    delta = jp.arctan2(up[1], up[2]) - jp.arctan2(home[1], home[2])
    angle = jp.arctan2(jp.sin(delta), jp.cos(delta))
    derivative = jp.cross(up, gyro)
    rate = (up[2] * derivative[1] - up[1] * derivative[2]) / jp.maximum(up[1] ** 2 + up[2] ** 2, .1)
    return angle, rate


def roll_costs(gyro, gravity, home_gravity, allowance):
    angle, rate = roll_state(gyro, gravity, home_gravity)
    excess = jp.maximum(jp.abs(angle) - allowance, 0.) / jp.deg2rad(4.)
    angle_cost = 2. * (jp.sqrt(1. + excess ** 2) - 1.)
    rate_cost = 2. * (jp.sqrt(1. + (rate / .6) ** 2) - 1.)
    return angle_cost, rate_cost, angle, rate


def motor_jitter_cost(current, previous, previous_previous):
    # A second difference weights high frequency, not the size of a slow swing.
    second = current - 2. * previous + previous_previous
    return 2. * (jp.sqrt(1. + jp.mean(jp.square(second / .025))) - 1.)


def deployment_envelope_costs(gravity, home_gravity, heading_error, translating):
    def angles(g):
        return jp.array([jp.arctan2(-g[0], jp.hypot(g[1], g[2])), jp.arctan2(g[1], g[2])])
    delta = angles(gravity) - angles(home_gravity)
    delta = jp.arctan2(jp.sin(delta), jp.cos(delta))
    # Leave support-transfer room; penalize the large excursions seen on hardware.
    tilt = jp.maximum(jp.abs(delta) - jp.deg2rad(jp.array([10., 8.])), 0.) / jp.deg2rad(5.)
    heading = jp.maximum(jp.abs(heading_error) - jp.deg2rad(5.), 0.) / jp.deg2rad(5.)
    return jp.sum(tilt ** 2), heading ** 2 * translating


def stability_costs(gyro, gravity, home_gravity, vertical_velocity, angle_allowance,
                    rate_scale=.8, vertical_scale=.08):
    tilt = tilt_velocity(gyro, gravity)
    unit = gravity / jp.maximum(jp.linalg.norm(gravity), 1e-6)
    home = home_gravity / jp.maximum(jp.linalg.norm(home_gravity), 1e-6)
    angle = jp.arccos(jp.clip(jp.dot(unit, home), -1. + 1e-7, 1. - 1e-7))
    excess = jp.maximum(angle - angle_allowance, 0.) / angle_allowance
    energy = jp.sum(jp.square(tilt)) / rate_scale ** 2
    # Smooth bounded-growth gradients, including at exactly zero motion.
    rate_cost = 2. * (jp.sqrt(1. + energy) - 1.)
    vertical_cost = 2. * (jp.sqrt(1. + (vertical_velocity / vertical_scale) ** 2) - 1.)
    attitude_cost = 2. * (jp.sqrt(1. + excess ** 2) - 1.)
    return rate_cost, vertical_cost, attitude_cost, jp.sum(jp.square(tilt)), angle


def stability_statistics(gyros, gravities, vertical_velocities, home_gravity):
    gyro, gravity = np.asarray(gyros), np.asarray(gravities)
    unit = gravity / np.linalg.norm(gravity, axis=1, keepdims=True)
    tilt = gyro - unit * np.sum(gyro * unit, axis=1, keepdims=True)
    home = np.asarray(home_gravity) / np.linalg.norm(home_gravity)
    angle = np.arccos(np.clip(unit @ home, -1., 1.))
    up, home_up = -unit, -home
    roll = np.arctan2(up[:, 1], up[:, 2]) - np.arctan2(home_up[1], home_up[2])
    roll = np.arctan2(np.sin(roll), np.cos(roll))
    derivative = np.cross(up, gyro)
    roll_rate = (up[:, 2] * derivative[:, 1] - up[:, 1] * derivative[:, 2]) / np.maximum(up[:, 1] ** 2 + up[:, 2] ** 2, .1)
    return dict(body_tilt_rate_rms_rad_s=float(np.sqrt(np.mean(np.sum(tilt ** 2, axis=1)))),
                body_tilt_rate_p95_rad_s=float(np.percentile(np.linalg.norm(tilt, axis=1), 95)),
                body_tilt_from_home_p95_deg=float(np.degrees(np.percentile(angle, 95))),
                body_vertical_speed_rms_m_s=float(np.sqrt(np.mean(np.asarray(vertical_velocities) ** 2))),
                body_roll_rms_deg=float(np.degrees(np.sqrt(np.mean(roll ** 2)))),
                body_roll_p95_deg=float(np.degrees(np.percentile(np.abs(roll), 95))),
                body_roll_peak_to_peak_deg=float(np.degrees(np.ptp(roll))),
                body_roll_mean_deg=float(np.degrees(np.mean(roll))),
                body_roll_rate_rms_rad_s=float(np.sqrt(np.mean(roll_rate ** 2))))


def stability_summary(reports):
    rows = [row for report in reports for row in report["results"]]
    return {name: float(np.mean([row[name] for row in rows])) for name in
            ("body_tilt_rate_rms_rad_s", "body_tilt_from_home_p95_deg", "body_vertical_speed_rms_m_s")}


def stability_selection(reference, candidate):
    """Stability cannot improve by suppressing a working walking direction."""
    problems = []
    required = ("progress_ratio", "body_tilt_rate_rms_rad_s", "body_tilt_from_home_p95_deg",
                "body_vertical_speed_rms_m_s")
    if any(not all(name in row and np.isfinite(row[name]) for name in required)
           for report in candidate for row in report["results"]):
        return {name: None for name in required[1:]}, ["Incomplete/nonfinite stability evaluation; cannot select"]
    for before, after in zip(reference, candidate, strict=True):
        old = {(r["command"], r["friction"]): r for r in before["results"]}
        new = {(r["command"], r["friction"]): r for r in after["results"]}
        if old.keys() != new.keys():
            raise ValueError("Stability evaluation cases differ")
        for key, b in old.items():
            c = new[key]
            if c["fell"] or (b["task_passed"] and not c["task_passed"]):
                problems.append(f"{key}: fall or lost task case")
            if b["style_passed"] and not c["style_passed"]:
                problems.append(f"{key}: lost clearance/alternation case")
            if abs(c["progress_ratio"] - 1.) > abs(b["progress_ratio"] - 1.) + .15:
                problems.append(f"{key}: speed tracking regressed")
            if c["body_tilt_rate_rms_rad_s"] > b["body_tilt_rate_rms_rad_s"] * 1.15 + .05:
                problems.append(f"{key}: trunk sway regressed")
    baseline, result = stability_summary(reference), stability_summary(candidate)
    if result["body_tilt_rate_rms_rad_s"] > .9 * baseline["body_tilt_rate_rms_rad_s"]:
        problems.append("Mean trunk tilt-rate RMS has not improved by at least 10%")
    if result["body_vertical_speed_rms_m_s"] > baseline["body_vertical_speed_rms_m_s"] * 1.1 + .005:
        problems.append("Mean vertical bounce regressed")
    if result["body_tilt_from_home_p95_deg"] > baseline["body_tilt_from_home_p95_deg"] * 1.1 + 1.:
        problems.append("Mean trunk tilt excursion regressed")
    return result, problems


def gait_retention_regressions(reference, candidate):
    problems = []
    for before, after in zip(reference, candidate, strict=True):
        old = {(row["command"], row["friction"]): row for row in before["results"]}
        new = {(row["command"], row["friction"]): row for row in after["results"]}
        if old.keys() != new.keys():
            raise ValueError("Gait retention cases differ")
        for key, b in old.items():
            c = new[key]
            for field, fraction, slack, label in (
                    ("swing_peak_median_m", .9, .001, "swing height"),
                    ("foot_stride_median_m", .85, .002, "stride length")):
                values = [np.asarray(row.get(field, []), dtype=float) for row in (b, c)]
                if any(v.shape != (2,) or not np.isfinite(v).all() for v in values):
                    problems.append(f"{key}: incomplete {label} retention metrics")
                elif np.any(values[1] < np.maximum(0., fraction * values[0] - slack)):
                    problems.append(f"{key}: {label} regressed")
    return problems


def task_balance_stop_reason(steps, consecutive_regressions):
    if steps >= 8_000_000 and consecutive_regressions >= 3:
        return "Balanced stability sacrificed task/clearance for three screens; recover protected checkpoint"
    return None


def roll_stability_selection(reference, candidate, preserve_swing=False):
    result, problems = stability_selection(reference, candidate)
    required = ("body_roll_rms_deg", "body_roll_p95_deg", "body_roll_rate_rms_rad_s")
    groups = [[row for report in reports for row in report["results"]] for reports in (reference, candidate)]
    if any(not all(name in row and np.isfinite(row[name]) for name in required) for rows in groups for row in rows):
        result.update({name: None for name in required})
        return result, problems + ["Incomplete roll-specific evaluation"]
    before, after = [{name: float(np.mean([row[name] for row in rows])) for name in required} for rows in groups]
    result.update(after)
    result["body_roll_worst_p95_deg"] = max(row["body_roll_p95_deg"] for row in groups[1])
    result["roll_goal_passed"] = all(row["body_roll_rms_deg"] <= 4. and row["body_roll_p95_deg"] <= 6. for row in groups[1])
    if after["body_roll_rms_deg"] > .8 * before["body_roll_rms_deg"]:
        problems.append("Mean roll RMS has not improved by at least 20%")
    if after["body_roll_p95_deg"] > .85 * before["body_roll_p95_deg"]:
        problems.append("Mean roll P95 has not improved by at least 15%")
    for old, new in zip(groups[0], groups[1], strict=True):
        if new["body_roll_p95_deg"] > old["body_roll_p95_deg"] + .5:
            problems.append(f"{new['command']}: a case has worse roll excursion")
    if preserve_swing:
        problems.extend(gait_retention_regressions(reference, candidate))
    return result, problems
