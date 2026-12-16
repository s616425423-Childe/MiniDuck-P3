"""Repeat the 40 start phases in simulation from the repository root."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
sys.dont_write_bytecode = True
sys.path[:0] = ["vendor", "training", "tools"]
import numpy as np
from evaluate_heading_transfer import kernel, policy_type, scenario, verify_sources


def main():
    verify_sources()
    path = Path(__file__).resolve().with_name("miniduck_policy.onnx")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["onnx_sha256"]:
        raise ValueError("ONNX and JSON do not match")
    adapter = policy_type()
    policy = adapter.load(path)
    policy.warmup()
    summarize = kernel.summarize
    cases = []

    def measure(rows, command_name, command, origin, heading, dt, fell, home_gravity):
        out = summarize(rows, command_name, command, origin, heading, dt, fell, home_gravity)
        c, s = np.cos(heading), np.sin(heading)
        xy = (np.asarray(rows["xy"]) - origin) @ np.array([[c, -s], [s, c]])
        hits = np.flatnonzero(xy[:, 0] >= 2.0)
        end = int(hits[0]) + 1 if hits.size else len(xy)
        lost = bool(fell and end == len(xy))
        cases.append(dict(phase=phase, seed=seed, finished=bool(hits.size) and not lost,
                          fell=lost, seconds=round(end * dt, 3),
                          max_cross_cm=100 * float(abs(xy[:end, 1]).max())))
        return out

    # Capture the trajectory before the original summary discards per-tick positions.
    kernel.summarize = measure
    try:
        for phase in range(40):
            seed = 31480 + phase
            result = kernel.run_case(policy.infer, policy.contract, adapter, "forward",
                                     scenario("nominal", seed), seconds=50, initial_phase=phase,
                                     speeds=(.06, .08, .35), friction=.6, heading_source="integrated")
            if len(cases) != phase + 1 or (result.get("runtime_error") and not result["fell"]):
                raise RuntimeError(str(result.get("runtime_error") or "Missing trajectory"))
            print(json.dumps(cases[-1]), flush=True)
    finally:
        kernel.summarize = summarize
    success = [r["seconds"] for r in cases if r["finished"]]
    peaks = [r["max_cross_cm"] for r in cases]
    print(json.dumps(dict(sha256=sha, finished=len(success), falls=sum(r["fell"] for r in cases),
                          mean_seconds=statistics.mean(success) if success else None,
                          mean_peak_cm=statistics.mean(peaks), worst_cm=max(peaks))))


if __name__ == "__main__":
    main()
