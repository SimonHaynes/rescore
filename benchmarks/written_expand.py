"""Compare training with extra concert windows against the same held-out works."""

import argparse

import numpy as np

from rescore.transcriber import score_attacks, score_parts, score_values
from benchmarks.onset_fusion import fit as fit_attacks
from benchmarks.written_attacks import publish, sample
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE, WORK, attack_metrics, measured, records, reference, save, summarize
from benchmarks.written_learn import fit
from benchmarks.written_metrics import written_metrics
from benchmarks.written_timbre import features, model_path as labels_path, train
from benchmarks.written_values import prepare, sample as value_sample, estimate, model_path as values_path
from benchmarks.written_parts import part_metrics
from rescore.transcriber.written import attribute


def predict(r,params):
    probability, at = score_attacks.scores(r["t"],r["features"],params)
    return probability,at


def attacks(training, split, name):
    rows=[sample(r,"control") for r in training]
    print("training attack model",len(rows),sum(len(r["t"]) for r in rows),flush=True)
    params=fit_attacks(rows)
    del rows
    publish(CACHE/"models"/f"attacks-control-{name}.npz",**params)
    results=[]
    for row in records(split):
        ref=reference(row)
        r=sample(row,"control")
        prob,at=predict(r,params)
        keep=score_attacks.select(r["t"],r["j"],prob,at,.22)
        scores={}
        for k in range(22,41,2):
            ids=keep[prob[keep]>=k/100]
            scores[str(k)]=attack_metrics(ref,list(zip(at[ids],r["j"][ids]+24,strict=True)))
        results.append(measured(row,scores))
    stats=summarize(results)
    save(WORK/f"expanded-attacks-{name}.json",{"summary":stats,"recordings":results})
    print("F1", {key:stats["all"][key]["f1"] for key in scores},flush=True)


def values(training,split,name):
    pairs=[value_sample(row,"joint") for row in training]
    x,y=[np.concatenate(v) for v in zip(*pairs,strict=True)]
    del pairs
    print("training value model",x.shape,y.sum(),flush=True)
    params=fit(x,y)
    publish(values_path(name,"context","joint"),**params)
    del x,y
    results=[]
    for row in records(split):
        ref,notes,beats,ticks=prepare(row,False,"joint")
        prob=score_values.probabilities(notes,beats,ticks,params)
        lengths=score_values.choose(ticks,prob,(len(beats)-1)*48)
        results.append(measured(row,{"model":written_metrics(ref,estimate(notes,ticks,lengths))}))
    stats=summarize(results)
    save(WORK/f"expanded-values-{name}.json",{"summary":stats,"recordings":results})
    print("values", {k:v["model"]["joint_f1"] for k,v in stats.items()},flush=True)


def instruments(training,split,name,view):
    from benchmarks.written_notes import read_notes
    model=train(training,view)
    publish(labels_path(view,name),**model)
    result=[]
    for row in records(split):
        notes=read_notes(row)
        x=features(row,notes,view)
        prob=score_parts.probabilities(x,model,int(model["features"]))
        ref=reference(row)
        scores={}
        for cutoff in (1.,.5,.35):
            est=attribute(notes,prob,strength=.45,doubling=cutoff)
            for note in est:
                note["part"]=note["instrument"]
            scores[str(cutoff)]=part_metrics(ref,est)
        result.append(measured(row,scores))
    stats=summarize(result)
    save(WORK/f"expanded-{view}-{name}.json",{"summary":stats,"recordings":result})
    print(view,{k:v["0.35"]["instrument_f1"] for k,v in stats.items()},flush=True)


def run(stage, job):
    training=records("train","dev") if stage=="full" else records("train")
    extra=list(available())
    if len(extra)!=26:
        raise ValueError("Expected 26 complete auxiliary training recordings")
    training+=extra
    split="regression" if stage=="full" else "dev"
    name=f"extended-{stage}"
    if job=="attacks":
        attacks(training,split,name)
    elif job=="values":
        values(training,split,name)
    else:
        instruments(training,split,name,job)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["dev","full"],default="dev")
    parser.add_argument("job",choices=["attacks","values","timbre","spatial"])
    run(**vars(parser.parse_args()))
