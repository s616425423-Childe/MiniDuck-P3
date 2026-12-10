"""Pure observation/action code shared with the real runtime, no hardware IO."""
import importlib.util
from classroom_paths import DEPLOYMENT

RUNTIME = DEPLOYMENT/'mini_bdx_runtime/mini_bdx_runtime/mujoco_heading_policy.py'


def policy_type():
    spec = importlib.util.spec_from_file_location('classroom_heading_policy',RUNTIME)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HeadingPolicy
