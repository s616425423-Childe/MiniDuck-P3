"""Per-swing diagnostics; separate gait appearance from locomotion/safety gates."""

import numpy as np


LATERAL_DIRECTIONS = {"left", "right"}
STYLE_DIRECTIONS = {"forward", "backward", "yaw_left", "yaw_right"} | LATERAL_DIRECTIONS
STYLE_GATE_VERSION = "six_direction_gait_v1"


def stride_balance(row):
    strides = row.get("foot_stride_median_m", [0., 0.])
    return float(min(strides) / max(max(strides), 1e-9))


def swing_statistics(contacts, heights, dt=.02, foot_positions=None):
    contacts, heights = np.asarray(contacts, dtype=bool), np.asarray(heights)
    peaks, durations, strides = [[], []], [[], []], [[], []]
    elapsed, peak = np.zeros(2), np.zeros(2)
    touchdown_count, small_bouts = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    previous_landing = [None, None]
    # Require observing take-off first; discard an incomplete initial swing.
    seen_stance = np.zeros(2, dtype=bool)
    for i, (contact, height) in enumerate(zip(contacts, heights)):
        for foot in range(2):
            if not contact[foot]:
                elapsed[foot] += dt
                peak[foot] = max(peak[foot], height[foot])
                continue
            if seen_stance[foot] and elapsed[foot] > 0.:
                if elapsed[foot] >= .08 - 1e-9 and peak[foot] >= .006:
                    peaks[foot].append(peak[foot])
                    durations[foot].append(elapsed[foot])
                    touchdown_count[foot] += 1
                    if foot_positions is not None:
                        landing = np.asarray(foot_positions[i, foot, :2])
                        if previous_landing[foot] is not None:
                            strides[foot].append(float(np.linalg.norm(landing - previous_landing[foot])))
                        previous_landing[foot] = landing.copy()
                elif peak[foot] >= .002:
                    small_bouts[foot] += 1
            seen_stance[foot] = True
            elapsed[foot] = peak[foot] = 0.
    def quantile(values, q):
        return [float(np.quantile(v, q)) if v else 0. for v in values]
    medians = quantile(peaks, .5)
    return {
        "swing_peak_median_m": medians,
        "swing_peak_p10_m": quantile(peaks, .1),
        "swing_air_median_s": quantile(durations, .5),
        "swing_counts": touchdown_count.tolist(),
        "small_air_bouts": small_bouts.tolist(),
        "touchdown_rate_hz": float(touchdown_count.sum() / max(len(contacts) * dt, dt)),
        "lift_symmetry_ratio": float(min(medians) / max(max(medians), 1e-9)),
        "foot_stride_median_m": quantile(strides, .5),
        "double_support_fraction": float(np.mean(np.all(contacts, axis=1))) if len(contacts) else 0.,
    }


def style_passes_gate(row):
    """Lower lateral lift is acceptable; short, unequal shuffling steps are not."""
    if row["command"] not in STYLE_DIRECTIONS:
        return False
    lateral = row["command"] in LATERAL_DIRECTIONS
    height, lower_height = (.010, .006) if lateral else (.018, .012)
    return (row.get("motion_passed", False)
            and min(row.get("swing_counts", [0, 0])) >= 3
            and min(row.get("swing_peak_median_m", [0., 0.])) >= height
            and min(row.get("swing_peak_p10_m", [0., 0.])) >= lower_height
            and min(row.get("swing_air_median_s", [0., 0.])) >= .14
            and 1.8 <= row.get("touchdown_rate_hz", 0.) <= 3.3
            and row.get("lift_symmetry_ratio", 0.) >= .65
            and (not lateral or stride_balance(row) >= .65)
            and sum(row.get("small_air_bouts", [999, 999])) <= sum(row.get("swing_counts", [0, 0])))


def style_quality(row):
    """Bounded dense ranking while learning; no bonus for excessive leg lifting."""
    if row.get("fell", True) or row.get("progress_ratio", 0.) < .25:
        return 0.
    lift = min(row.get("swing_peak_median_m", [0., 0.]))
    air = min(row.get("swing_air_median_s", [0., 0.]))
    count = sum(row.get("swing_counts", [0, 0]))
    chatter = sum(row.get("small_air_bouts", [0, 0]))
    lateral = row["command"] in LATERAL_DIRECTIONS
    target = .012 if lateral else .022
    balance = stride_balance(row) if lateral else 1.
    return float(min(lift / target, 1.) * min(air / .18, 1.) * balance
                 * row.get("lift_symmetry_ratio", 0.) * count / max(count + chatter, 1))


def expressive_rank(summaries):
    """Never trade locomotion gates for appearance when selecting a checkpoint."""
    return (min(len(s["moving_directions"]) for s in summaries),
            sum(s["moving_cases"] for s in summaries),
            sum(s["passed_cases"] for s in summaries),
            sum(s["style_passed_cases"] for s in summaries),
            min(s["style_quality_min"] for s in summaries),
            sum(s["style_quality_mean"] for s in summaries),
            -sum(s["mean_cross_track_m"] for s in summaries),
            -sum(s["mean_speed_ratio_error"] for s in summaries))
