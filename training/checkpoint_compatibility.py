"""Omit null initializer defaults in independent checkpoint metadata only.

The pinned Brax saver writes null, while its loader incorrectly indexes the
initializer registry using None. Omitting the default-valued key preserves
the network constructor and all tensor bytes; source checkpoints stay intact.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

INITIALIZERS = ("policy_network_kernel_init_fn", "value_network_kernel_init_fn",
                "q_network_kernel_init_fn", "mean_kernel_init_fn")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_config(config):
    from ml_collections import ConfigDict
    # ConfigDict.to_dict copies containers but keeps JAX function identities;
    # deepcopy(PjitFunction) can strip the registered __name__ used by Brax.
    result = config.to_dict()
    values = result["network_factory_kwargs"]
    for name in INITIALIZERS:
        if name in values and values[name] is None:
            del values[name]
    return ConfigDict(result)


def derive(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Keep an immutable source and a new derivative")
    configuration = source/"ppo_network_config.json"
    values = json.loads(configuration.read_text())
    if values["observation_size"] != dict(state=[73], privileged_state=[172]) or values["action_size"] != 10:
        raise ValueError("Only the checked73/172/10 checkpoint is supported")
    removed = {name: values["network_factory_kwargs"][name] for name in INITIALIZERS
        if name in values["network_factory_kwargs"] and values["network_factory_kwargs"][name] is None}
    if not removed:
        raise ValueError("No null-initializer loader mismatch to repair")
    hashes = {str(p.relative_to(source)): digest(p) for p in source.rglob("*") if p.is_file()}
    output.mkdir(parents=True)
    destination = output/"training/checkpoints"/source.name
    shutil.copytree(source, destination)
    for name in removed:
        del values["network_factory_kwargs"][name]
    (destination/"ppo_network_config.json").write_text(json.dumps(values, sort_keys=True)+"\n")
    contract = source.parent.parent/"policy_contract.json"
    shutil.copyfile(contract, destination.parent.parent/"policy_contract.json")
    for name, sha in hashes.items():
        if digest(source/name) != sha:
            raise ValueError("Source checkpoint changed during derivation")
        if name != "ppo_network_config.json" and digest(destination/name) != sha:
            raise ValueError("A tensor or Orbax metadata byte changed")
    report = dict(complete=True, derivative_checkpoint=str(destination), source_checkpoint=str(source),
        source_file_sha256=hashes, source_contract_sha256=digest(contract),
        derivative_config_sha256=digest(destination/"ppo_network_config.json"),
        removed_default_null_keys=removed, unchanged_tensor_and_orbax_metadata_bytes=True,
        hardware_access=False, new_training_samples=0, hardware_accepted=False,
        note="Same weights/normalizer/critic, default initializer omission only; not new training or a passed gait")
    (output/"derivation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.source, args.output), indent=2), flush=True)


if __name__ == "__main__":
    main()
