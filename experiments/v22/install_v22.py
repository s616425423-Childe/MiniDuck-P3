#!/usr/bin/env python3
"""Safe V22 installer on completed V21. Keeps the installed V21 source until run."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path.home()/'miniducktraining_classroom'
PKG=Path(__file__).resolve().parent
SRC=ROOT/'training/classroom_environment.py'
EXPECTED='46df9320437d3264e5e85cf6bdbe8f13801043d29fe8f9d9196af4cf3ad4bf20'


def check_checkpoint(version,output,step):
    folder=ROOT/'outputs'/output
    ckpt=folder/'checkpoints'/f'{step:012d}'
    progress=folder/'progress.json'
    if not progress.is_file() or not (ckpt/'ppo_network_config.json').is_file():
        raise RuntimeError(version+' completed checkpoint missing, no change')
    d=json.loads(progress.read_text())
    if d.get('complete') is not True or str(ckpt) not in d.get('checkpoints',[]):
        raise RuntimeError(version+' incomplete or checkpoint not recorded, no change')


def main():
    if not SRC.is_file() or hashlib.sha256(SRC.read_bytes()).hexdigest()!=EXPECTED:
        raise RuntimeError('Current installed source must exactly match V21; no change')
    check_checkpoint('V18','3050ti_v18_path_control',12288000)
    check_checkpoint('V21','3050ti_v21_guarded_refinement',24576000)
    root_config=ROOT/'configs'
    backup=ROOT/'backups/v22_before_install'
    config_files=[root_config/f'train_3050ti_v22_{s}.json' for s in ('backward','left')]
    if backup.exists() or any(p.exists() for p in config_files) or any((ROOT/'outputs'/f'3050ti_v22_{s}').exists() for s in ('backward','left')):
        raise RuntimeError('V22 already installed or output exists; no overwrite')
    for skill in ('backward','left'):
        source=PKG/'patch'/f'classroom_environment_{skill}.py'
        config=PKG/'patch'/f'train_3050ti_v22_{skill}.json'
        compile(source.read_text(),str(source),'exec')
        if hashlib.sha256(source.read_bytes()).hexdigest()!={'backward':'ea1f2f9c0be10a7a4b0f7ed560f1eccc304158b10e35b229c8588cab1d16a10c','left':'df56b0de702e47231123ea90f8324e63791cf2040ad657e94f55905a9e637010'}[skill]:
            raise RuntimeError('V22 packaged training source hash mismatch')
        c=json.loads(config.read_text())
        assert c['ppo']['num_timesteps']==16384000 and c['ppo']['num_evals']==5 and c['ppo']['num_envs']==64
        assert c['warm_start_checkpoint']=='outputs/3050ti_v18_path_control/checkpoints/000012288000'
        assert source.read_text().count('return self._v17_init(state)')==2
    backup.mkdir(parents=True)
    shutil.copy2(SRC,backup/'classroom_environment.py')
    try:
        for skill,out in zip(('backward','left'),config_files):
            shutil.copy2(PKG/'patch'/f'train_3050ti_v22_{skill}.json',out)
    except BaseException:
        for p in config_files:
            if p.exists():p.unlink()
        raise
    print('V22 installed. Source remains V21 until training script sets each specialist.')
    print('Backup:',backup)
    print('Both specialists warm-start immutable V18 final checkpoint.')

if __name__=='__main__':main()
