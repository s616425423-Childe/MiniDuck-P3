#!/usr/bin/env python3
"""Independent, direction-specific screening on unchanged course development suites."""
import argparse
import json
from pathlib import Path

SUITES={'geometry72':72,'clock96':96}
DIRS=('forward','backward','left','right','yaw_left','yaw_right')


def summarize(path):
    rows=[]
    for suite,n in SUITES.items():
        f=path/f'{suite}.json'
        obj=json.loads(f.read_text())
        if obj.get('complete') is not True or len(obj.get('results',[]))!=n or obj.get('thresholds_unchanged') is not True:
            raise ValueError(f'Not a complete original evaluation: {f}')
        rows.extend(obj['results'])
    result={}
    for d in DIRS:
        records=[x for x in rows if x.get('command')==d]
        if len(records)!=28:
            raise ValueError(f'Expected 28 {d} cases, got {len(records)} in {path}')
        result[d]={'total':len(records),
                   'passed':sum(bool(x.get('gait_acceptance_passed')) for x in records),
                   'fell':sum(bool(x.get('fell')) for x in records),
                   'smooth':sum(float(x['action_delta_rms'])<=.25 for x in records),
                   'motion':sum(bool(x.get('motion_passed')) for x in records)}
    return result


def select(root):
    baseline=root/'baseline_v18'
    if not (baseline/'checkpoint.txt').is_file():
        raise ValueError('Missing V18 baseline validation')
    base=summarize(baseline)
    result={'selection_is_development_only':True,'hardware_accepted':False,
            'source':'V18 149/816 final historic baseline',
            'rule':'For each specialty require >=1 extra strict pass in its 28 target cases, no more than 1 extra fall, and no more than 1 fewer smooth case; otherwise route to V18.',
            'development_suites':list(SUITES),
            'baseline':base,'selected':{},'candidates':{}}
    for skill,d in [('backward','backward'),('left','left')]:
        candidates=[]
        for p in sorted(root.glob(f'{skill}_*')):
            if not p.is_dir() or not (p/'checkpoint.txt').is_file():continue
            ck=(p/'checkpoint.txt').read_text().strip()
            if not Path(ck).is_dir(): raise ValueError('Missing checkpoint '+ck)
            stats=summarize(p)
            candidates.append(dict(label=p.name,checkpoint=ck,metrics=stats[d]))
        if len(candidates)!=4:
            raise ValueError(f'{skill}: require 4 checkpoints, found {len(candidates)}')
        b=base[d]
        eligible=[c for c in candidates if c['metrics']['passed']>=b['passed']+1
                  and c['metrics']['fell']<=b['fell']+1
                  and c['metrics']['smooth']>=b['smooth']-1]
        eligible.sort(key=lambda c:(c['metrics']['passed'],-c['metrics']['fell'],
                                    c['metrics']['smooth'],c['metrics']['motion']),reverse=True)
        result['candidates'][skill]=candidates
        result['selected'][skill]=eligible[0] if eligible else None
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('validation_root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    data=select(a.validation_root)
    a.output.write_text(json.dumps(data,indent=2)+'\n')
    for name,item in data['selected'].items():
        print(name,'=>',item['label'] if item else 'baseline_v18',flush=True)

if __name__=='__main__':main()
