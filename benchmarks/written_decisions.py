"""Compare how many instruments should play a shared pitch, without changing the clock."""

import argparse
import json
from collections import Counter

import numpy as np

from rescore.transcriber import score_parts, written
from benchmarks.written_eval import WORK, maps, records, reference, save
from benchmarks.written_instruments import data
from benchmarks.written_notes import read_notes
from benchmarks.written_symbolic import _events


def counts(row, tag, models):
    # Evaluate a grid of decisions at fixed pitch, notation and pickup.
    # No test annotations are used by the predictor or for setting its clock.
    folder = WORK / "drafts" / tag
    score = json.loads((folder / (row["id"] + ".json")).read_text())
    metrics = json.loads((folder / (row["id"] + ".metrics.json")).read_text())
    offset = metrics["scores"]["xml"]["offset_ticks"]
    notes = read_notes(row, params=models["attacks"])
    batch = data(row)
    assert np.allclose(batch["seconds"][:,0], [n["start"] for n in notes])
    from benchmarks.written_eval import beat_grid
    neural = maps(row) if models["config"].get("phrase_weight") else None
    timeline, ticks, duration, _ = written.rhythm(notes, beat_grid(row), models, neural=neural)
    assert timeline["bars"] == score["bars"]
    pitch = batch["seconds"][:,2].astype(int)
    odds = batch["seconds"][:,3]
    events = list(zip(pitch,ticks+offset,duration,strict=True))
    gold = _events(reference(row))
    counts = Counter(n[:3] for n in gold)
    freq = Counter(gold)
    # Rows that would be duplicated in the same chain have the same pitch
    # and position. The final check re-runs the full voice allocator and XML.
    hits = np.array([counts[n] for n in events])
    label = np.array([[freq[(*n,name)] for name in score_parts.NAMES] for n in events])
    model = models["parts"]
    trees = score_parts.probabilities(batch["x"], {k:v for k,v in model.items() if k not in ("w0","g_w0")}, int(model["features"]))
    if "g_w0" in model:
        from rescore.transcriber import score_context
        graph = score_context.relations(batch["seconds"], batch["successor"])
        mlp = score_context.predict(batch["x"], model, graph)
    else:
        mlp = score_parts.neural(batch["x"], model)
    correct = []
    for blend in (0.,.35,.50,.65,.8,1.):
        prob = score_parts.constrain(pitch, trees*(1-blend)+mlp*blend)
        smooth = score_parts.smooth(notes,prob,1.)
        prior = np.log(prob.clip(1e-10))
        delta = np.log(smooth.clip(1e-10))-prior
        for strength in (0.,.25,.45,.7,1.):
            order = np.argsort(-(prior+strength*delta),axis=1,kind="stable")[:,:2]
            right = np.take_along_axis(label,order,axis=1)>0
            rtime = np.take_along_axis(batch["y"],order,axis=1)
            first = right[:,0].sum()
            one = np.count_nonzero(hits)
            second = np.take_along_axis(prob,order[:,1:],axis=1).ravel()
            first_time = rtime[:,0].sum()
            for source,rule in [
                ("mix",second), ("trees",np.sort(trees,axis=1)[:,-2]),
                ("any", np.maximum(prob.sum(1)-prob.max(1),0.)),
            ]:
                for cutoff in (.22,.26,.30,.32,.35,.38,.41,.43,.45,.46,.48,.5,.55,.6,1.):
                    threshold = cutoff*(1.85 if source=="any" else 1.)
                    extra = (rule >= threshold)&(odds>=.5)
                    den = len(gold)+len(events)+extra.sum()
                    correct.append((blend,strength,source,cutoff,
                        (one+np.count_nonzero(extra&(hits>1)))*200/den,
                        (first+np.count_nonzero(extra&right[:,1]))*200/den,
                        (first_time+np.count_nonzero(extra&rtime[:,1]))*200/den,
                        extra.mean()*100))
    keys = [row[:4] for row in correct]
    values = np.array([row[4:] for row in correct])
    return keys,values


def run(tag):
    models = written.load(WORK/"models"/(tag+".npz"))
    rows = records("dev")
    results=[]
    for j,row in enumerate(rows,1):
        keys,items=counts(row,tag,models)
        results.append(items)
        print(j,row["id"],flush=True)
    mean=np.mean(results,axis=0)
    values=[(*k,*v.round(4)) for k,v in zip(keys,mean,strict=True)]
    save(WORK/("decisions-"+tag+".json"),values)
    for source in ("mix","trees","any"):
        options=[r for r in values if r[2]==source]
        print(source)
        for score in (4,5,6):
            print("best",score,max(options,key=lambda x:x[score]))
        print("best combined",max(options,key=lambda x:x[4]+1.5*x[5]+x[6]))
    print("controls",[r for r in values if r[0] in (.5,.65) and r[1] == .45 and r[2] == "mix" and r[3] in (.35,.46)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="dev-v4")
    run(**vars(parser.parse_args()))
