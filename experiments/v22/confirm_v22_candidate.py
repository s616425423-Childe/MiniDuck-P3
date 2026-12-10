#!/usr/bin/env python3
"""Full 816-case guardrail; never promote a worse candidate as final."""
import argparse
import json
from pathlib import Path
SIZES={'geometry72':72,'clock96':96,'pressure120':120,'response48':48,
       'combined144':144,'history336':336}

def summarize(folder):
    rows=[]
    for suite,n in SIZES.items():
        p=folder/f'{suite}.json'
        data=json.loads(p.read_text())
        if data.get('complete') is not True or data.get('thresholds_unchanged') is not True or len(data.get('results',[]))!=n:
            raise ValueError('Unexpected incomplete/modified official evaluation '+str(p))
        rows.extend(data['results'])
    if len(rows)!=816:raise ValueError('Incomplete official test')
    return dict(passes=sum(bool(x.get('gait_acceptance_passed')) for x in rows),
       falls=sum(bool(x.get('fell')) for x in rows),
       smooth=sum(float(x['action_delta_rms'])<=.25 for x in rows),
       directions={d:sum(bool(x.get('gait_acceptance_passed')) for x in rows if x['command']==d)
                   for d in ('forward','backward','left','right','yaw_left','yaw_right')})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('selection',type=Path)
    p.add_argument('evaluation_dir',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    selection=json.loads(a.selection.read_text())
    stats=summarize(a.evaluation_dir)
    has_expert=any(selection['selected'].values())
    acceptable=bool(has_expert and stats['smooth']>=815 and
        ((stats['passes']>149 and stats['falls']<=18) or
         (stats['passes']>=149 and stats['falls']<18)))
    # If no specialist passes development screening, the candidate is already
    # byte-identical to V18 and can remain at its final location.
    if not has_expert:acceptable=True
    record=dict(candidate_metrics=stats,v18_reference=dict(passes=149,falls=18,smooth=816),
       contains_new_expert=has_expert,candidate_accepted=acceptable,
       final_decision='candidate' if acceptable and has_expert else 'baseline_v18',
       rule='Composite must improve passes without more falls, or reduce falls without fewer passes, with >=815 smooth; else fallback to V18.',
       selection_not_independent_holdout=True,hardware_accepted=False)
    a.output.write_text(json.dumps(record,indent=2)+'\n')
    print('V22 complete official evaluation',stats,'accepted',acceptable)
if __name__=='__main__':main()
