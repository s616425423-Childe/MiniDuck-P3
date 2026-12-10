"""Export the exact deterministic 75-input Brax SiLU/tanh actor, CPU only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from brax.training.agents.ppo import checkpoint


def export(path, destination):
    path, destination = Path(path).resolve(), Path(destination).resolve()
    config = json.loads((path / "ppo_network_config.json").read_text())
    contract = json.loads((path.parent.parent / "policy_contract.json").read_text())
    kwargs = config["network_factory_kwargs"]
    if (contract["schema"] != "miniduck_mujoco_headless_75_heading"
            or config["observation_size"]["state"] != [75]
            or config["action_size"] != 10
            or not config["normalize_observations"]
            or kwargs["activation"] != "silu"
            or kwargs["distribution_type"] != "tanh_normal"
            or kwargs["mean_clip_scale"] is not None):
        raise ValueError("Exporter only supports the audited normalized SiLU/tanh actor")
    metadata_path = destination.with_suffix(".json")
    if destination.exists() or metadata_path.exists():
        raise FileExistsError("Refusing to overwrite a frozen candidate")
    params = checkpoint.load(str(path))
    mean = np.asarray(params[0].mean["state"], dtype=np.float32)
    std = np.asarray(params[0].std["state"], dtype=np.float32)
    if mean.shape != (75,) or std.shape != (75,) or not np.all(std > 0):
        raise ValueError("Invalid normalizer")
    layers = params[1]["params"]
    sizes = [75, *kwargs["policy_hidden_layer_sizes"], 20]
    if set(layers) != {f"hidden_{i}" for i in range(len(sizes) - 1)}:
        raise ValueError("Unexpected actor parameter tree")
    constants = [numpy_helper.from_array(mean, "mean"), numpy_helper.from_array(std, "std")]
    nodes = [helper.make_node("Sub", ["observation", "mean"], ["centered"]),
             helper.make_node("Div", ["centered", "std"], ["normalized"])]
    previous = "normalized"
    for i in range(len(sizes) - 1):
        layer = layers[f"hidden_{i}"]
        kernel, bias = np.asarray(layer["kernel"]), np.asarray(layer["bias"])
        if kernel.shape != (sizes[i], sizes[i + 1]) or bias.shape != (sizes[i + 1],):
            raise ValueError("Unexpected dense layer shape")
        constants.extend([numpy_helper.from_array(kernel, f"w{i}"),
                          numpy_helper.from_array(bias, f"b{i}")])
        nodes.extend([helper.make_node("MatMul", [previous, f"w{i}"], [f"mm{i}"]),
                      helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"dense{i}"])])
        previous = f"dense{i}"
        if i < len(sizes) - 2:
            nodes.extend([helper.make_node("Sigmoid", [previous], [f"sigmoid{i}"]),
                          helper.make_node("Mul", [previous, f"sigmoid{i}"], [f"silu{i}"])])
            previous = f"silu{i}"
    # Brax NormalTanhDistribution.mode = tanh(first half of the logits).
    constants.append(numpy_helper.from_array(np.arange(10, dtype=np.int64), "mean_indices"))
    nodes.extend([helper.make_node("Gather", [previous, "mean_indices"], ["action_mean"], axis=1),
                  helper.make_node("Tanh", ["action_mean"], ["action"])])
    graph = helper.make_graph(nodes, "miniduck_heading_actor",
                              [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 75])],
                              [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 10])], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    infer = jax.jit(checkpoint.load_policy(path, deterministic=True))
    rng = np.random.default_rng(20261005)
    observations = np.concatenate([mean[None], np.zeros((1, 75)),
                                   mean + std * rng.normal(size=(256, 75)),
                                   mean + 4 * std * rng.normal(size=(256, 75))]).astype(np.float32)
    error = 0.
    for obs in observations:
        expected = np.asarray(infer({"state": jp.asarray(obs)}, jax.random.PRNGKey(0))[0])
        actual = session.run(["action"], {"observation": obs[None]})[0][0]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        error = max(error, float(np.max(np.abs(actual - expected))))
    metadata = dict(contract, checkpoint=str(path), onnx_sha256=hashlib.sha256(model.SerializeToString()).hexdigest(),
                    export_parity={"samples": len(observations), "max_abs_error": error},
                    hardware_accepted=False, diagnostic_only=True,
                    heading_estimator="gyro/gravity relative yaw for short supervised probe only")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(model.SerializeToString())
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"model": str(destination), "sha256": metadata["onnx_sha256"],
                      "parity": metadata["export_parity"], "hardware_accepted": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
