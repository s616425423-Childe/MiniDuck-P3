#!/usr/bin/env python3
"""V28 guarded install. Never writes the active training environment until the runner starts."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path.home()/'miniducktraining_classroom'
PKG=Path(__file__).resolve().parent
ACTIVE=ROOT/'training/classroom_environment.py'
RESTORED_SHA='46df9320437d3264e5e85cf6bdbe8f13801043d29fe8f9d9196af4cf3ad4bf20'
SIZES={'geometry72':72,'clock96':96,'pressure120':120,'response48':48,'combined144':144,'history336':336}
SOURCES={
'forward': 'outputs/3050ti_v18_path_control/checkpoints/000012288000',
'backward':'outputs/3050ti_v27_history_robust/checkpoints/000009216000'}
SAMPLES={'forward':8192000,'backward':12288000}
PATCH_SHA={'forward':'4fe90d0f644f5917eec9ba9816e77d82552fe978f1368e0070ba3fac86c90178',
           'backward':'12c52f49399485574b3c1c473c9f2914d1400d9ae3b11250647e38a4d79d5c05'}

def check_previous():
    assert ACTIVE.is_file(), 'Active source missing'
    actual=hashlib.sha256(ACTIVE.read_bytes()).hexdigest()
    if actual!=RESTORED_SHA:raise RuntimeError('当前源码不是 V27 正常恢复版本；禁止覆盖。实际 SHA='+actual)
    for skill in SOURCES:
        patch=PKG/'patch'/f'classroom_environment_{skill}.py'
        compile(patch.read_text(),str(patch),'exec')
        assert hashlib.sha256(patch.read_bytes()).hexdigest()==PATCH_SHA[skill]
        cfg=json.loads((PKG/'patch'/f'train_3050ti_v28_{skill}.json').read_text())
        assert cfg['warm_start_checkpoint']==SOURCES[skill]
        assert cfg['ppo']['num_timesteps']==SAMPLES[skill]
        assert cfg['ppo']['num_evals']==5 and cfg['ppo']['num_envs']==64
    for version,output,samples,count in [
        ('v18','3050ti_v18_path_control',12288000,3),
        ('v27','3050ti_v27_history_robust',12288000,4)]:
        p=ROOT/'outputs'/output/'progress.json'
        data=json.loads(p.read_text())
        assert data['complete'] is True and data['actual_new_actor_samples']==samples
        assert len(data['checkpoints'])==count
    for skill,path in SOURCES.items():
        ckpt=ROOT/path
        assert (ckpt/'ppo_network_config.json').is_file(), f'Missing {skill} checkpoint'
    v27_select=json.loads((ROOT/'outputs/v27_history_robust_validation/full_decision.json').read_text())
    assert v27_select['candidate_accepted'] is False and v27_select['final_decision']=='v22_baseline'
    v27_sel=json.loads((ROOT/'outputs/v27_history_robust_validation/selection.json').read_text())
    assert v27_sel['selected'] is None
    baseline=ROOT/'student_models/miniduck_v22_selected.onnx'
    v27=ROOT/'student_models/miniduck_v27_selected.onnx'
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert baseline.is_file() and v27.is_file() and h(baseline)==h(v27)
    assert h(baseline)==json.loads(baseline.with_suffix('.json').read_text())['onnx_sha256']
    # V27 evaluator selected exactly V22; use its reports for a baseline without recomputation.
    rows=[]
    for suite,n in SIZES.items():
        p=ROOT/'outputs/evaluation_v27_selected'/f'{suite}.json'
        obj=json.loads(p.read_text())
        assert obj['complete'] is True and obj['thresholds_unchanged'] is True
        assert len(obj['results'])==n
        rows+=obj['results']
    assert len(rows)==816 and sum(bool(r['gait_acceptance_passed']) for r in rows)==176
    assert sum(bool(r['fell']) for r in rows)==18
    return h(baseline)

def main():
    sha=check_previous()
    blockers=[ROOT/'backups/v28_before_install',ROOT/'outputs/3050ti_v28_forward',
        ROOT/'outputs/3050ti_v28_backward',ROOT/'outputs/v28_straight_validation',
        ROOT/'outputs/evaluation_v28_candidate',ROOT/'outputs/evaluation_v28_selected',
        ROOT/'outputs/videos_v28_straight',ROOT/'student_models/miniduck_v28_candidate.onnx',
        ROOT/'student_models/miniduck_v28_selected.onnx']
    blockers +=[ROOT/'configs'/f'train_3050ti_v28_{s}.json' for s in SOURCES]
    if any(p.exists() for p in blockers):
        raise FileExistsError('V28 安装/训练结果已经存在；拒绝覆盖旧数据。')
    backup=blockers[0]
    backup.mkdir(parents=True)
    shutil.copy2(ACTIVE,backup/'classroom_environment.py')
    for skill in SOURCES:
        shutil.copy2(PKG/'patch'/f'train_3050ti_v28_{skill}.json',
                     ROOT/'configs'/f'train_3050ti_v28_{skill}.json')
    print('V28 installed, forward V18 and backward V27 phase_03 Checkpoints checked.')
    print('V22 fallback SHA:',sha)
    print('Current source NOT overwritten. Runner temporarily patches and restores it.')
if __name__=='__main__': main()
