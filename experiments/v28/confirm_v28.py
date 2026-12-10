#!/usr/bin/env python3
"""Full 816 decision: course checker unchanged, protect each direction and stability."""
import argparse,json
from pathlib import Path
SIZES={'geometry72':72,'clock96':96,'pressure120':120,'response48':48,'combined144':144,'history336':336}
DIRECTIONS=('forward','backward','left','right','yaw_left','yaw_right')

def summarize(folder):
    rows=[]
    for suite,n in SIZES.items():
        o=json.loads((folder/f'{suite}.json').read_text())
        if o.get('complete') is not True or o.get('thresholds_unchanged') is not True or len(o.get('results',[]))!=n:
            raise ValueError('Invalid 816 suite '+suite)
        rows+=o['results']
    if len(rows)!=816:raise RuntimeError('Wrong suite count')
    mean=lambda arr,k:sum(float(r[k]) for r in arr)/len(arr)
    directions={}
    for d in DIRECTIONS:
        part=[r for r in rows if r['command']==d]
        assert len(part)==136
        directions[d]=dict(passes=sum(bool(r['gait_acceptance_passed']) for r in part),
            falls=sum(bool(r['fell']) for r in part),
            mean_max_yaw_deg=mean(part,'max_yaw_deviation_deg') if d in ('forward','backward') else None,
            mean_max_cross_m=mean(part,'max_cross_track_m') if d in ('forward','backward') else None)
    return dict(passes=sum(bool(r['gait_acceptance_passed']) for r in rows),
        falls=sum(bool(r['fell']) for r in rows),
        smooth=sum(float(r['action_delta_rms'])<=.25 for r in rows),directions=directions)

def decide(candidate,baseline,selection):
    c=summarize(candidate);b=summarize(baseline)
    if (b['passes'],b['falls'],b['smooth'])!=(176,18,816):
        raise RuntimeError('V22 benchmark mismatch; protect existing policy')
    chosen=selection['selected']
    routed=[skill for skill,v in chosen.items() if v is not None]
    same_other=all(c['directions'][d]['passes']>=b['directions'][d]['passes'] and
        c['directions'][d]['falls']<=b['directions'][d]['falls']
        for d in DIRECTIONS if d not in routed)
    no_regression=all(c['directions'][d]['passes']>=b['directions'][d]['passes'] and
        c['directions'][d]['falls']<=b['directions'][d]['falls'] for d in routed)
    # Reject extra yaw and sideways drift, even when passes happen to improve.
    straight_safe=all(c['directions'][d]['mean_max_yaw_deg']<=
        b['directions'][d]['mean_max_yaw_deg']+0.75 and
        c['directions'][d]['mean_max_cross_m']<=
        b['directions'][d]['mean_max_cross_m']*1.02 for d in routed)
    # A major path reduction at equal pass count is still a meaningful improvement.
    improved= c['passes']>b['passes'] or any(
        c['directions'][d]['mean_max_cross_m']<=
        b['directions'][d]['mean_max_cross_m']*.82 for d in routed)
    accepted=bool(routed and same_other and no_regression and straight_safe and improved and
        c['passes']>=b['passes'] and c['falls']<=b['falls'] and c['smooth']>=815)
    return dict(candidate=c,baseline=b,selected_skills=routed,
        candidate_accepted=accepted,
        final_decision='v28_composite' if accepted else 'v22_baseline',
        rule='>=176 strict passes, <=18 falls, >=815 smooth, no directional loss, and improved straightness/passes without yaw degradation; else V22.',
        not_independent_holdout=True,physical_robot_use_authorized=False)

def main():
    p=argparse.ArgumentParser()
    for name in ('selection','candidate','baseline','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    r=decide(a.candidate,a.baseline,json.loads(a.selection.read_text()))
    a.output.write_text(json.dumps(r,indent=2)+'\n')
    print('V28 full decision:',r['final_decision'],'candidate passes:',r['candidate']['passes'],
          'falls:',r['candidate']['falls'])
if __name__=='__main__':main()
