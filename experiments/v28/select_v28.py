#!/usr/bin/env python3
"""Guard forward and backward specialists independently with unmodified dev suites."""
import argparse,json
from pathlib import Path
SIZES={'geometry72':72,'clock96':96,'history336':336}
SKILLS={'forward':'forward','backward':'backward'}

def read(folder):
    out=[]
    for suite,n in SIZES.items():
        p=folder/f'{suite}.json';data=json.loads(p.read_text())
        if data.get('complete') is not True or data.get('thresholds_unchanged') is not True or len(data.get('results',[]))!=n:
            raise ValueError('Invalid development suite '+str(p))
        out += [(suite,r) for r in data['results']]
    return out

def stats(rows,direction):
    clean=[r for s,r in rows if s!='history336' and r['command']==direction]
    hist=[r for s,r in rows if s=='history336' and r['command']==direction]
    phase20=[r for r in hist if r.get('actual_motion_start_phases')==[20]]
    if (len(clean),len(hist),len(phase20))!=(28,56,28):
        raise RuntimeError(f'Unexpected {direction} cases: {len(clean)},{len(hist)},{len(phase20)}')
    mean=lambda rr,k:sum(float(r[k]) for r in rr)/len(rr)
    passed=lambda rr:sum(bool(r['gait_acceptance_passed']) for r in rr)
    falls=lambda rr:sum(bool(r['fell']) for r in rr)
    return dict(clean_passes=passed(clean),history_passes=passed(hist),
        clean_falls=falls(clean),history_falls=falls(hist),phase20_falls=falls(phase20),
        max_yaw_mean_deg=mean(clean+hist,'max_yaw_deviation_deg'),
        clean_cross_m=mean(clean,'max_cross_track_m'),
        history_cross_m=mean(hist,'max_cross_track_m'),
        cross_m=mean(clean+hist,'max_cross_track_m'),
        history_progress=mean(hist,'progress_ratio'),
        phase20_progress=mean(phase20,'progress_ratio'),
        smooth=sum(float(r['action_delta_rms'])<=.25 for r in clean+hist),
        cases=84)

def eligible(skill,c,b):
    common=(c['clean_falls']<=b['clean_falls'] and
        c['history_falls']<=b['history_falls'] and
        c['smooth']>=b['smooth']-1 and
        c['max_yaw_mean_deg']<=b['max_yaw_mean_deg']+1.0 and
        c['clean_passes']>=b['clean_passes'] and
        c['history_passes']>=b['history_passes'] and
        .55<=c['history_progress']<=1.8)
    improved=(c['clean_passes']+c['history_passes']>b['clean_passes']+b['history_passes'] or
        c['cross_m']<.86*b['cross_m'])
    if skill=='backward':
        common=common and c['phase20_falls']<=b['phase20_falls'] and \
             c['phase20_progress']<=min(2.0,b['phase20_progress'])
    return common and improved and c['cross_m']<=b['cross_m']*1.02

def select(validation,baseline):
    b_rows=read(baseline)
    baselines={s:stats(b_rows,s) for s in SKILLS}
    selections={};candidates={}
    for skill in SKILLS:
        b=baselines[skill];options=[]
        for i in range(1,5):
            label=f'{skill}_{i:02d}';p=validation/label
            checkpoint=(p/'checkpoint.txt').read_text().strip()
            if not (Path(checkpoint)/'ppo_network_config.json').is_file():
                raise FileNotFoundError('Checkpoint missing '+checkpoint)
            m=stats(read(p),skill)
            options.append(dict(label=label,checkpoint=checkpoint,metrics=m,
                                eligible=eligible(skill,m,b)))
        candidates[skill]=options
        good=[r for r in options if r['eligible']]
        good.sort(key=lambda r:(r['metrics']['clean_passes']+r['metrics']['history_passes'],
                    -r['metrics']['history_falls'],-r['metrics']['cross_m'],
                    -r['metrics']['max_yaw_mean_deg']),reverse=True)
        selections[skill]=good[0] if good else None
    return dict(baseline=baselines,candidates=candidates,selected=selections,
        development_suites=list(SIZES),fallback='V22 176/816 with 18 falls',
        no_independent_holdout=True,physical_robot_use_authorized=False,
        rule='Each expert must improve directional passes or lateral path, with no additional falls, no yaw degradation, 75->10 unchanged; final untouched 816 decides.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('validation',type=Path)
    p.add_argument('baseline',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=select(a.validation,a.baseline)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    for s,v in result['selected'].items():
        print(s,'selected',v['label'] if v else 'V22 baseline')
if __name__=='__main__':main()
