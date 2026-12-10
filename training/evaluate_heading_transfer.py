"""Explicit75/40 entry to the unchanged816 deployment-clock/plant cases."""

import argparse
import json
from pathlib import Path

import mujoco

from checkpoint_compatibility import digest
from portable_policy import policy_type, RUNTIME
from offline_checks import deployment_clock as kernel
from offline_checks.evaluate_clock import cases as original_clock_cases
from offline_checks.native_components import aggregate, scenario
from official_headless.paths import ROOT, verify_sources
from portable_evidence import BANK, checked_bank, checked_evidence
from plant_checks.evaluate import conditions as original_plant_conditions, checked_geometry, geometry_identity
from plant_checks.models import FIELDS
from plant_checks.scope import bench_resistance_scope, plant_scope

COUNTS = dict(clock96=96, pressure120=120, response48=48, geometry72=72, combined144=144, history336=336)


def clock_cases75(suite):
    for name, profile, seconds, speeds, friction, phase, direction in original_clock_cases(suite):
        if phase not in (0, 13):
            raise ValueError("Unknown source73 half-cycle index")
        yield name, profile, seconds, speeds, friction, 20 if phase == 13 else 0, direction


def plant_conditions75(suite, evidence):
    for row in original_plant_conditions(suite, evidence):
        row = dict(row)
        if row["phase"] not in (0, 13):
            raise ValueError("Unknown source73 half-cycle index")
        phase = 20 if row["phase"] == 13 else 0
        if "legacy_phase" in row and row["legacy_phase"] != phase:
            raise ValueError("Original75 history phase identity changed")
        row["phase"] = phase
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--suite", choices=tuple(COUNTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-reference", type=Path)
    args = parser.parse_args()
    if args.output.exists() or ((args.suite == "combined144") != bool(args.geometry_reference)):
        parser.error("Fresh output required;combined144 needs its exact geometry72 control")
    verify_sources()
    adapter = policy_type()
    policy = adapter.load(args.policy)
    policy.warmup()
    is_clock = args.suite in ("clock96", "pressure120")
    bank, metadata, evidence = (None, None, None) if is_clock else (*checked_bank(), checked_evidence())
    conditions = list(clock_cases75(args.suite) if is_clock else plant_conditions75(args.suite, evidence))
    if len(conditions) != COUNTS[args.suite]:
        raise ValueError("Incomplete unchanged condition matrix")
    reference = checked_geometry(args.geometry_reference, args.policy) if args.geometry_reference else None
    paths = [Path(__file__), RUNTIME, args.policy, args.policy.with_suffix(".json"), ROOT/"sources.lock.json"]
    paths += [path for directory in ("official_headless", "offline_checks", "plant_checks", "heading_transfer")
        for path in (ROOT/directory).glob("*.py")]
    if args.geometry_reference:
        paths.append(args.geometry_reference)
    hashes = {} if is_clock else dict(evidence["source_sha256"])
    hashes.update({str(path.resolve()): digest(path) for path in paths})
    report = dict(complete=False, suite=args.suite, expected_cases=len(conditions), results=[],
        policy=str(args.policy.resolve()), source_sha256=hashes, hardware_access=False,
        servo_commands_sent=0, candidate_promotion=False, hardware_accepted=False,
        physical_parameters_identified=False, thresholds_unchanged=True,
        actor_input_size=75, phase_period_steps=40, initial_phase_features=[1., 0.],
        source73_phase_to75_phase={"0": 0, "13": 20}, reset_lowest_sole_height_m=.0015,
        matched_disabled_controls=0, fresh_holdout_used=False,
        note="Same development physics/gait criteria;explicit protected75 ABI/40 clock,not73 conversion or real success rate")
    if not is_clock:
        report.update(bank_source_indices=metadata["source_indices"], template_check=evidence["template_check"],
            limitations=evidence["limitations"], source_bank=str(BANK))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        temporary.replace(args.output)

    save()
    for condition in conditions:
        if is_clock:
            suite, profile, seconds, speeds, friction, phase, direction = condition
            settings = scenario(profile, 1701)
            row = kernel.run_case(policy.infer, policy.contract, adapter, direction, settings,
                seconds=seconds, initial_phase=phase, speeds=speeds, friction=friction, heading_source="integrated")
            row.update(suite=suite, profile=profile, seconds_per_motion=seconds,
                nominal_floor_friction=friction, perturbations=settings)
        else:
            index = condition["bank_offset"]
            values = None if index is None else {field: bank[field][index] for field in FIELDS}
            kwargs = dict(seconds=6., initial_phase=condition["phase"], speeds=condition["speeds"],
                friction=.6, heading_source="integrated")
            nominal = args.suite == "history336" and index is None
            if nominal:
                plain = kernel.run_case(policy.infer, policy.contract, adapter, condition["command"], scenario("nominal", 1701), **kwargs)
            with plant_scope(values, clearance=.0015, resistance_strength=condition["resistance_strength"], peaks=condition["peaks"]) as scope:
                if condition["bench_force"] is not None:
                    with bench_resistance_scope(evidence["resistance_specification"], condition["bench_force"]) as force:
                        core = kernel.run_case(policy.infer, policy.contract, adapter, condition["command"], scenario("nominal", 1701), **kwargs)
                    response = force.statistics()
                else:
                    core = kernel.run_case(policy.infer, policy.contract, adapter, condition["command"], scenario("nominal", 1701), **kwargs)
                    response = None
            if nominal:
                if plain != core:
                    raise ValueError("Disabled history changed nominal full result")
                report["matched_disabled_controls"] += 1
            row = dict(core, core_result=core, condition=condition, bank_offset=index,
                bank_source_index=None if index is None else metadata["source_indices"][index],
                suite=condition["suite"], profile=condition["profile"], response_scenario=response,
                contact_history=scope["history"].statistics())
            if reference is not None and condition["bench_force"] is False:
                if reference[geometry_identity(row)] != core:
                    raise ValueError("Disabled resistance changed complete geometry control")
                report["matched_disabled_controls"] += 1
        report["results"].append(row)
        save()
        print("HEADING75_EXTENDED_CASE", len(report["results"]), "/", len(conditions), args.suite,
            row["command"], "gait", row["gait_acceptance_passed"], "fell", row["fell"], flush=True)
    expected_controls = dict(combined144=72, history336=24).get(args.suite, 0)
    if (mujoco.get_mjcb_passive() is not None or report["matched_disabled_controls"] != expected_controls
            or any(digest(path) != sha for path, sha in hashes.items())):
        raise ValueError("Incomplete controls,leaked callback or changed source")
    report.update(complete=True, passed=sum(row["gait_acceptance_passed"] for row in report["results"]),
        falls=sum(row["fell"] for row in report["results"]), directions=aggregate(report["results"]),
        all_runtime_clocks_passed=all(row["runtime_clock_passed"] for row in report["results"]))
    save()


if __name__ == "__main__":
    main()
