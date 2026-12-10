"""Run explicit73 deployment-clock/pressure diagnostics; never touches hardware."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from official_headless.paths import ROOT, verify_sources
from .policy import Policy73
from .deployment_clock import run_case
from .native_components import COMMANDS, PROFILES, scenario, aggregate


def cases(suite):
    if suite == "clock96":
        for name, seconds, speeds in (
                ("standard", 6., (.06, .08, .35)), ("low", 6., (.04, .06, .25)),
                ("long_standard", 12., (.06, .08, .35)), ("long_low", 12., (.04, .06, .25))):
            for friction in (.6, 1.):
                for phase in (0, 13):
                    for direction in COMMANDS:
                        yield name, "nominal", seconds, speeds, friction, phase, direction
    elif suite == "pressure120":
        for profile in PROFILES:
            for phase in (0, 13):
                for direction in COMMANDS:
                    yield "pressure_standard", profile, 6., (.06, .08, .35), .6, phase, direction
    else:
        raise ValueError("Unknown complete suite")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("clock96", "pressure120"), default="clock96")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output, not an overwritten experiment")
    verify_sources()
    paths = [*Path(__file__).parent.glob("*.py"),
        *ROOT.joinpath("official_headless").glob("*.py"), ROOT/"sources.lock.json",
        args.policy.resolve(), args.policy.resolve().with_suffix(".json")]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    policy = Policy73.load(args.policy)
    policy.warmup()
    conditions = list(cases(args.suite))
    report = dict(complete=False, expected_cases=len(conditions), results=[],
        policy=str(args.policy.resolve()), suite=args.suite, source_sha256=hashes,
        hardware_access=False, servo_commands_sent=0, hardware_accepted=False,
        candidate_promotion=False, physical_parameters_identified=False,
        initial_phase_features=[0., 0.], reset_lowest_sole_height_m=.0005,
        thresholds_unchanged=True, note="Offline comparison, not certification. "
        "New73 actor has no heading input; heading is still integrated for diagnostics. "
        "Native72, geometry and measured-response/history screens remain separately required.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        temporary.replace(args.output)

    save()
    for suite, profile, seconds, speeds, friction, phase, direction in conditions:
        settings = scenario(profile, 1701)
        row = run_case(policy.infer, policy.contract, Policy73, direction, settings,
            seconds=seconds, initial_phase=phase, speeds=speeds, friction=friction,
            heading_source="integrated")
        row.update(suite=suite, profile=profile, seconds_per_motion=seconds,
            nominal_floor_friction=friction, perturbations=settings)
        report["results"].append(row)
        save()
        print("CLOCK_CASE", len(report["results"]), "/", len(conditions), suite, profile,
              phase, direction, "fell", row["fell"], "gait", row["gait_acceptance_passed"], flush=True)
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != sha for p, sha in hashes.items()):
        raise ValueError("Frozen diagnostic input changed")
    report.update(complete=True, passed=sum(r["gait_acceptance_passed"] for r in report["results"]),
        falls=sum(r["fell"] for r in report["results"]),
        all_runtime_clocks_passed=all(r["runtime_clock_passed"] for r in report["results"]),
        directions=aggregate(report["results"]))
    save()


if __name__ == "__main__":
    main()
