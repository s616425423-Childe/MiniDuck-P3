#!/usr/bin/env python3
"""Install V18 only on exact V17 source, preserving all prior work."""
from pathlib import Path
import hashlib,json,shutil
root=Path.home()/'miniducktraining_classroom'
pkg=Path(__file__).resolve().parent
current=root/'training/classroom_environment.py'
expected='6bf6d3dd0a822d3346b3444f863536f1071ba4491cdf1aba605e958c05a08edb'
if not current.is_file() or hashlib.sha256(current.read_bytes()).hexdigest()!=expected:
    got=hashlib.sha256(current.read_bytes()).hexdigest() if current.is_file() else 'missing'
    raise SystemExit('STOP: V17 source SHA256 mismatch: '+got+'; no files changed')
prior_run=root/'outputs/3050ti_v17_balance/progress.json'
ckpt=root/'outputs/3050ti_v17_balance/checkpoints/000016384000'
if not prior_run.is_file() or not ckpt.is_dir() or not (ckpt/'ppo_network_config.json').is_file():
    raise SystemExit('STOP: V17 final checkpoint/progress missing; no files changed')
prior=json.loads(prior_run.read_text())
if prior.get('complete') is not True or str(ckpt) not in prior.get('checkpoints',[]):
    raise SystemExit('STOP: completed V17 checkpoint not verified; no files changed')
new_source=pkg/'patch/training/classroom_environment.py'
new_config=pkg/'patch/configs/train_3050ti_v18_path_control.json'
config=root/'configs/train_3050ti_v18_path_control.json'
backup=root/'backups/v18_before_install'
run=root/'outputs/3050ti_v18_path_control'
if backup.exists() or config.exists() or run.exists():
    raise SystemExit('STOP: V18 already installed or output exists; no files changed')
if not new_source.is_file() or not new_config.is_file():
    raise SystemExit('STOP: V18 package incomplete')
compile(new_source.read_text(),str(new_source),'exec')
cfg=json.loads(new_config.read_text())
assert cfg['ppo']['num_timesteps']==12288000
assert cfg['ppo']['num_envs']==64
assert cfg['ppo']['num_evals']==4
assert cfg['warm_start_checkpoint']==str(ckpt.relative_to(root))
assert new_source.read_text().count('return self._v17_init(state)')==2
assert new_source.read_text().count("'v18_anchor_xy'")==3
assert hashlib.sha256(new_source.read_bytes()).hexdigest()=='2c189426253568ac4520a4d1aea0156708820b3264dc38adbf84cfc9f8ae6050'
backup.mkdir(parents=True)
shutil.copy2(current,backup/'classroom_environment.py')
try:
    shutil.copy2(new_source,current)
    shutil.copy2(new_config,config)
except BaseException:
    shutil.copy2(backup/'classroom_environment.py',current)
    if config.exists(): config.unlink()
    raise
print('V18 installed: 12.288M path control from completed V17; prior results preserved.')
print('Source backup:',backup)
