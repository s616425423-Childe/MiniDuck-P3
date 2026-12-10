"""Complete73 known-geometry and measured-response screens, offline only."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco

from official_headless.paths import ROOT, verify_sources
from offline_checks import deployment_clock as kernel
from offline_checks.native_components import COMMANDS, aggregate, scenario
from offline_checks.policy import Policy73
from portable_evidence import checked_bank, checked_evidence, BANK
from .models import FIELDS
from .provenance import digest
from .scope import bench_resistance_scope, plant_scope

PROFILES = dict(bank_only=(0., (0., 0.)), bank_gain_resistance=(1., (0., 0.)),
    bank_contact_history_equal=(1., (.009, .009)),
    bank_contact_history_asymmetric=(1., (.009, .015)))


def conditions(suite, evidence):
    if suite == "history336":
        for original in evidence["conditions"]:
            nominal = original["profile"] == "unchanged_nominal"
            model = None if nominal else int(original["model"].removeprefix("existing_geometry_bank_"))
            strength, peaks = (0., (0., 0.)) if nominal else PROFILES[original["profile"]]
            phase = original["initial_phase"]
            if phase not in (0, 20) or model not in (None, 0, 1, 2, 3, 4, 5):
                raise ValueError("Unexpected historical phase or model")
            yield dict(suite=original["suite"], profile=original["profile"], bank_offset=model,
                phase=0 if phase == 0 else 13, legacy_phase=phase, command=original["command"],
                speeds=evidence["template"]["specifications"]["command_speeds"][original["suite"]],
                resistance_strength=strength, peaks=peaks, bench_force=None)
    elif suite == "response48":
        for speed_suite, speeds in (("low", (.04, .06, .25)), ("standard", (.06, .08, .35))):
            for phase in (0, 13):
                for direction in COMMANDS:
                    for enabled in (False, True):
                        yield dict(suite=speed_suite, profile="local_left_knee_resistance" if enabled else "nominal",
                            bank_offset=None, phase=phase, command=direction, speeds=speeds,
                            resistance_strength=0., peaks=(0., 0.), bench_force=enabled)
    elif suite in ("geometry72", "combined144"):
        for model in range(6):
            for phase in (0, 13):
                for direction in COMMANDS:
                    for enabled in ((None,) if suite == "geometry72" else (False, True)):
                        yield dict(suite="low", profile="geometry_with_resistance" if enabled else "geometry_only",
                            bank_offset=model, phase=phase, command=direction, speeds=(.04, .06, .25),
                            resistance_strength=0., peaks=(0., 0.), bench_force=enabled)
    else:
        raise ValueError("Unknown complete suite")


def geometry_identity(row):
    return row["bank_offset"], row["initial_phase"], row["command"]


def checked_geometry(path, policy):
    document = json.loads(path.read_text())
    if (not document.get("complete") or document.get("suite") != "geometry72"
            or len(document.get("results", [])) != 72
            or document["source_sha256"].get(str(policy.resolve())) != digest(policy)
            or document["source_sha256"].get(str(BANK)) != digest(BANK)):
        raise ValueError("Need a complete geometry72 for this exact actor/bank")
    result = {geometry_identity(row): row["core_result"] for row in document["results"]}
    if len(result) != 72:
        raise ValueError("Duplicate geometry identities")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("response48", "geometry72", "combined144", "history336"), required=True)
    parser.add_argument("--geometry-reference", type=Path)
    args = parser.parse_args()
    if args.output.exists() or ((args.suite == "combined144") != bool(args.geometry_reference)):
        parser.error("Fresh output required; combined144 also requires its geometry72 reference")
    verify_sources()
    bank, metadata = checked_bank()
    evidence = checked_evidence()
    policy = Policy73.load(args.policy)
    policy.warmup()
    reference = checked_geometry(args.geometry_reference, args.policy) if args.geometry_reference else None
    rows = list(conditions(args.suite, evidence))
    expected = dict(response48=48, geometry72=72, combined144=144, history336=336)[args.suite]
    if len(rows) != expected:
        raise ValueError("Incomplete fixed condition matrix")
    hashes = dict(evidence["source_sha256"])
    paths = [*Path(__file__).parent.glob("*.py"),
        *ROOT.joinpath("offline_checks").glob("*.py"), *ROOT.joinpath("official_headless").glob("*.py"),
        ROOT/"sources.lock.json", args.policy.resolve(), args.policy.resolve().with_suffix(".json")]
    if args.geometry_reference:
        paths.append(args.geometry_reference)
    hashes.update({str(p.resolve()): digest(p) for p in paths})
    report = dict(complete=False, suite=args.suite, expected_cases=expected, results=[],
        hardware_access=False, servo_commands_sent=0, candidate_promotion=False,
        physical_parameters_identified=False, hardware_accepted=False,
        source_sha256=hashes, template_check=evidence["template_check"],
        unchanged_gait_gates=True, fresh_holdout_used=False, legacy_phase_mapping={"0": 0, "20": 13},
        reset_lowest_sole_height_m=.0005, bank_source_indices=metadata["source_indices"],
        limitations=evidence["limitations"], matched_disabled_controls=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        temporary.replace(args.output)

    save()
    for condition in rows:
        index = condition["bank_offset"]
        values = None if index is None else {field: bank[field][index] for field in FIELDS}
        kwargs = dict(seconds=6., initial_phase=condition["phase"], speeds=condition["speeds"],
                      friction=.6, heading_source="integrated")
        nominal = args.suite == "history336" and index is None
        if nominal:
            plain = kernel.run_case(policy.infer, policy.contract, Policy73, condition["command"],
                                    scenario("nominal", 1701), **kwargs)
        with plant_scope(values, clearance=.0005, resistance_strength=condition["resistance_strength"],
                peaks=condition["peaks"]) as scope:
            if condition["bench_force"] is not None:
                with bench_resistance_scope(evidence["resistance_specification"], condition["bench_force"]) as force:
                    core = kernel.run_case(policy.infer, policy.contract, Policy73, condition["command"],
                                           scenario("nominal", 1701), **kwargs)
                response = force.statistics()
            else:
                core = kernel.run_case(policy.infer, policy.contract, Policy73, condition["command"],
                                       scenario("nominal", 1701), **kwargs)
                response = None
        if nominal:
            if plain != core:
                raise ValueError("Disabled history wrapper changed the complete nominal result")
            report["matched_disabled_controls"] += 1
        row = dict(core, core_result=core, condition=condition, bank_offset=index,
            bank_source_index=None if index is None else metadata["source_indices"][index],
            suite=condition["suite"], profile=condition["profile"],
            response_scenario=response, contact_history=scope["history"].statistics())
        if reference is not None and condition["bench_force"] is False:
            if reference[geometry_identity(row)] != core:
                raise ValueError("Disabled combined force failed exact geometry dictionary parity")
            report["matched_disabled_controls"] += 1
        report["results"].append(row)
        save()
        print("PLANT_CASE", len(report["results"]), "/", expected, args.suite, index,
            condition["profile"], condition["phase"], condition["command"], "fell", core["fell"],
            "gait", core["gait_acceptance_passed"], flush=True)
    required_controls = dict(response48=0, geometry72=0, combined144=72, history336=24)[args.suite]
    if (mujoco.get_mjcb_passive() is not None or report["matched_disabled_controls"] != required_controls
            or any(digest(path) != sha for path, sha in hashes.items())):
        raise ValueError("Leaked callback, incomplete controls or changed frozen evidence")
    report.update(complete=True, passed=sum(row["gait_acceptance_passed"] for row in report["results"]),
        falls=sum(row["fell"] for row in report["results"]), directions=aggregate(report["results"]),
        all_runtime_clocks_passed=all(row["runtime_clock_passed"] for row in report["results"]))
    save()


if __name__ == "__main__":
    main()
