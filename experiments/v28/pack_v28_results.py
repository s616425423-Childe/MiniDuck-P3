#!/usr/bin/env python3
"""Package untouched suite results, model, expert selection, training metrics and videos."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,hashlib
ROOT=Path.home()/'miniducktraining_classroom'
OUT=Path('/mnt/e/ROSE5720/P3_v28_straight_line_results.zip')
SIZES={'geometry72':72,'clock96':96,'pressure120':120,'response48':48,
       'combined144':144,'history336':336}

def main():
    val=ROOT/'outputs/v28_straight_validation'
    ev=ROOT/'outputs/evaluation_v28_selected'
    model=ROOT/'student_models/miniduck_v28_selected.onnx';meta=model.with_suffix('.json')
    rows=[]
    for suite,n in SIZES.items():
        j=json.loads((ev/f'{suite}.json').read_text())
        assert j['complete'] is True and j['thresholds_unchanged'] is True and len(j['results'])==n
        rows += j['results']
    assert len(rows)==816
    assert hashlib.sha256(model.read_bytes()).hexdigest()==json.loads(meta.read_text())['onnx_sha256']
    assert (val/'selection.json').is_file() and (val/'full_decision.json').is_file()
    for skill,num in [('forward',8192000),('backward',12288000)]:
        p=ROOT/'outputs'/f'3050ti_v28_{skill}'/'progress.json'
        data=json.loads(p.read_text())
        assert data['complete'] is True and data['actual_new_actor_samples']==num
    if OUT.exists():raise FileExistsError(str(OUT))
    roots=[('outputs/evaluation_v28_selected','evaluation'),
           ('outputs/evaluation_v28_rejected_candidate','rejected_candidate_evaluation'),
           ('outputs/videos_v28_straight','videos'),
           ('outputs/v28_straight_validation','checkpoint_validation'),
           ('outputs/3050ti_v28_forward','training/forward'),
           ('outputs/3050ti_v28_backward','training/backward')]
    with ZipFile(OUT,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for source,alias in roots:
            d=ROOT/source
            if not d.is_dir():continue
            for file in sorted(d.rglob('*')):
                if file.is_file() and file.suffix in ('.json','.jsonl','.log','.txt','.mp4'):
                    z.write(file,alias+'/'+str(file.relative_to(d)))
        for f in (model,meta):z.write(f,'model/'+f.name)
        for skill in ('forward','backward'):
            c=ROOT/'configs'/f'train_3050ti_v28_{skill}.json'
            z.write(c,'training/'+c.name)
            logfile=ROOT/'outputs'/f'3050ti_v28_{skill}.console.log'
            if logfile.exists():z.write(logfile,f'training/{skill}/console.log')
    print('V28 results:',OUT,'passes:',sum(bool(r['gait_acceptance_passed']) for r in rows),
          'falls:',sum(bool(r['fell']) for r in rows))
if __name__=='__main__':main()
