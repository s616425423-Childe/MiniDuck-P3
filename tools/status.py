"""Inspect actual sample counts and the curriculum age without importing JAX."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('run',type=Path)
args=parser.parse_args()
cfg=json.loads((args.run/'run_config.json').read_text())
rows=[json.loads(line) for line in (args.run/'metrics.jsonl').read_text().splitlines()]
if rows:
    row=rows[-1]
    age=row['steps']/cfg['ppo']['num_envs']
    print(json.dumps(dict(actual_samples=row['steps'],planned_samples=cfg['ppo']['num_timesteps'],
        approximate_steps_per_env=age,elapsed_seconds=row['elapsed_seconds'],
        stage='final_robustness' if age>=100000 else 'randomization_ramp' if age>=50000 else 'gait_acquisition',
        metrics=row),indent=2))
