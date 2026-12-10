#!/usr/bin/env python3
"""Archive V22 immutable evidence, original 816-case reports and selection."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
ROOT=Path.home()/'miniducktraining_classroom'
EVAL=ROOT/'outputs/evaluation_v22_selected'
SEL=ROOT/'outputs/v22_specialist_validation'
OUT=Path('/mnt/e/ROSE5720/P3_v22_skill_specialists_results.zip')
SIZES={'geometry72':72,'clock96':96,'pressure120':120,'response48':48,'combined144':144,'history336':336}

def main():
    rows=[]
    for suite,n in SIZES.items():
        a=json.loads((EVAL/(suite+'.json')).read_text())
        assert a['complete'] is True and a.get('thresholds_unchanged') is True and len(a['results'])==n
        rows.extend(a['results'])
    assert len(rows)==816
    assert (SEL/'full_decision.json').is_file()
    if OUT.exists():raise FileExistsError('No overwriting previous result zip '+str(OUT))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(OUT,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for source,alias in [('outputs/evaluation_v22_selected','evaluation'),
                             ('outputs/videos_v22_specialists','videos'),
                             ('outputs/v22_specialist_validation','checkpoint_validation'),
                             ('outputs/evaluation_v22_rejected_candidate','rejected_candidate_evaluation')]:
            for f in sorted((ROOT/source).rglob('*')):
                if f.is_file() and f.suffix in ('.json','.log','.txt','.mp4'):
                    z.write(f,alias+'/'+str(f.relative_to(ROOT/source)))
        for f in ROOT.glob('student_models/miniduck_v22_selected.*'):
            z.write(f,'model/'+f.name)
        for skill in ('backward','left'):
            r=ROOT/'outputs'/f'3050ti_v22_{skill}'
            for f in r.glob('*.json*'):
                z.write(f,f'training/{skill}/{f.name}')
            cfg=ROOT/'configs'/f'train_3050ti_v22_{skill}.json'
            z.write(cfg,'training/'+cfg.name)
    summary={'complete_passes':sum(bool(x.get('gait_acceptance_passed')) for x in rows),
             'falls':sum(bool(x.get('fell')) for x in rows),
             'smooth':sum(float(x['action_delta_rms'])<=.25 for x in rows)}
    print('V22 zipped final result:',OUT,summary)
if __name__=='__main__':main()
