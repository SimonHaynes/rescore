"""Screen rhythmic spelling settings on the stored acoustic timing hypotheses."""
from __future__ import annotations
import argparse,json
from collections import Counter
import numpy as np
from rescore.transcriber import score_clock as clock, written
from benchmarks.written_eval import WORK,records,reference,save
from benchmarks.written_notes import read_notes
from benchmarks.written_symbolic import _best_translation

SETTINGS={
    "joint":{},
    "loose":dict(exposure=1.55),
    "strict":dict(complexity=2.5),
    "persistence":dict(persistence=3.),
    "prior":dict(prior=2.),
    "robust":dict(robust=True),
    "phrase":dict(robust=True,persistence=2.,prior=1.),
    "simple":dict(robust=True,persistence=2.,prior=1.,complexity=1.45),
    "conservative":dict(robust=True,persistence=2.,prior=1.,complexity=1.6,exposure=1.3),
    "sustain":dict(robust=True,persistence=3.5,prior=2.,complexity=1.3,exposure=1.25),
    "compact":dict(robust=True,persistence=4.,prior=2.5,complexity=2.,exposure=1.55),
    "clear":dict(robust=True,persistence=4.,prior=4.,complexity=3.,exposure=1.8),
}


def saved_beats(score):
    unit=4/score['beat_type']
    times=score['origin']+np.r_[0.,np.cumsum(score['beat_durations'])]
    positions=np.arange(int(np.ceil((len(times)-1)*unit))+1)/unit
    return clock.beat_seconds(positions,times)


def compare(notes,obs,beats,variants=SETTINGS):
    ref={(int(n['pitch']),round(n['quarter']*48),0,'') for n in obs}
    total=len(ref)
    vals={}
    for name,setting in variants.items():
        width=np.clip(.112*np.median(np.diff(beats)),.045,.09) if name.endswith('-spread') else .055
        t,step,_=clock.quantize(notes,beats,width=width,**setting)
        predicted={(int(n['pitch']),int(k),0,'') for n,k in zip(notes,t)}
        offset=_best_translation(ref,predicted)
        hits=sum((n,p+offset,0,'') in ref for n,p,*_ in predicted)
        def fraction(events,m):
            return sum(e[1]%m!=0 and e[1]%8!=0 for e in events)*100/len(events)
        vals[name]=dict(f1=200*hits/(total+len(predicted)),short=fraction(predicted,12),
                        ref_short=fraction(ref,12),rolloff=fraction(predicted,6),ref_rolloff=fraction(ref,6),
                        lost=len(notes)-len(predicted),offset=int(offset))
    return vals


def run(split,tag):
    params=written.load(WORK/'models'/'dev-v8.npz')['attacks']
    out=[]
    opts=SETTINGS|{k+'-spread':v for k,v in SETTINGS.items() if k in ('phrase','simple','conservative','sustain','compact')}
    for row in records(split):
        p=WORK/'drafts'/tag/(row['id']+'.json')
        score=json.loads(p.read_text())
        beats=saved_beats(score)
        notes=read_notes(row,params=params)
        item=compare(notes,reference(row),beats,opts)
        print(row['id'][:18],*[round(item[k]['f1'],2) for k in ('joint','phrase','conservative','compact')],flush=True)
        out.append(dict(id=row['id'],items=item))
    summary={k:{m:round(float(np.mean([r['items'][k][m] for r in out])),3) for m in item[k]} for k in item}
    for k,v in summary.items():print(k,*v.values(),flush=True)
    save(WORK/f'precision-{tag}.json',dict(summary=summary,recordings=out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=['dev','transfer'])
    p.add_argument("tag")
    run(**vars(p.parse_args()))
