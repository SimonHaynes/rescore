"""Ablate register, timbre and bidirectional assignment on the same detections."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from rescore.transcriber import lines, score_parts as parts
from benchmarks.written_attacks import acoustic, publish
from benchmarks.written_eval import CACHE, WORK, maps, measured, records, reference, save, summarize
from benchmarks.written_learn import fit
from benchmarks.written_metrics import match_events
from benchmarks.written_notes import read_notes
from benchmarks.written_parts import _normal_instrument, part_metrics


def features(row, notes, view):
    fingerprint = hashlib.sha256(inspect.getsource(parts.register).encode())
    fingerprint.update(inspect.getsource(parts.score_clock.clusters).encode())
    if view != "register":
        fingerprint.update(inspect.getsource(parts.timbre).encode())
        fingerprint.update(str(parts.STEP).encode())
    fingerprint.update(np.asarray([(n["start"], n["end"], n["pitch"], n["odds"], n["frame"])
                                   for n in notes]).tobytes())
    if view=="spatial":
        from rescore.transcriber import score_stereo
        fingerprint.update(Path(score_stereo.__file__).read_bytes())
    key = fingerprint.hexdigest()[:16]
    path = CACHE / "timbre" / view / (key + row["audio_sha256"] + ".npz")
    if not path.exists():
        blocks = [parts.register(notes)]
        if view != "register":
            blocks.append(parts.timbre(notes, maps(row), acoustic(row)))
        if view == "spatial":
            blocks.append(score_stereo.spatial(row["audio"], notes, offset=row.get("start",0.)))
        publish(path, x=np.column_stack(blocks).astype(np.float32))
    with np.load(path,allow_pickle=False) as z:
        return z["x"]


def targets(ref, notes):
    # Different instruments may share a single pitch/time candidate.
    y = np.zeros((len(notes),len(parts.NAMES)),bool)
    for j,name in enumerate(parts.NAMES):
        subset = [n for n in ref if _normal_instrument(n["instrument"])==name]
        y[[b for _,b in match_events(subset,notes)],j]=True
    return y


def train(rows, view):
    training = []
    for row in rows:
        notes = read_notes(row)
        y = targets(reference(row),notes)
        x = features(row,notes,view)
        valid = y.any(1)
        training.append((x[valid],y[valid]))
    x, y = [np.concatenate(a) for a in zip(*training,strict=True)]
    print(f"{view}: {len(rows)} clips, {x.shape}, instrument counts {y.sum(0).tolist()}",flush=True)
    params = {"features":x.shape[1]}
    for j,name in enumerate(parts.NAMES):
        if y[:,j].sum() < 20 or y[:,j].all():
            continue
        model = fit(x,y[:,j],iterations=55,leaves=9)
        params.update({name+"_"+key: val for key,val in model.items()})
    return params


def labels(notes, belief, strength, raw, doubling=1.):
    likelihood = parts.smooth(notes,belief,strength) if strength else belief
    chosen = []
    for i,n in enumerate(notes):
        order = np.argsort(-likelihood[i])
        for k,j in enumerate(order[:2]):
            if k and (raw[i,j]<doubling or n["odds"]<.5):
                break
            name = parts.NAMES[j]
            chosen.append({**n,"instrument":name, "part":name})
    return chosen


def separate(notes):
    for name in sorted({n["part"] for n in notes}):
        sub = [n for n in notes if n["part"]==name]
        spans = [(n["start"],n["end"],n["pitch"]) for n in sub]
        count = lines.how_many(spans, limit=2)
        for n, owner in zip(sub,lines.split(spans,count),strict=True):
            n["part"]=f"{name} {owner}"
    return notes


def model_path(view,stage):
    return CACHE/"models"/f"parts-{view}-{stage}.npz"


def run(view, split, cached):
    rows = records("train","dev") if split=="regression" else records("train")
    path = model_path(view,split)
    if cached and path.exists():
        with np.load(path,allow_pickle=False) as z:
            model=dict(z)
    else:
        model=train(rows,view)
        publish(path,**model)
    results = []
    for row in records(split):
        notes=read_notes(row)
        ref=reference(row)
        x=features(row,notes,view)
        prediction=parts.probabilities(x,model,int(model["features"]))
        pitch=np.array([n["pitch"] for n in notes])
        belief=parts.constrain(pitch,prediction)
        scores={}
        for name, strength, cutoff in (("independent",0,1),("smooth",.45,1),
                                        ("strong",.90,1),("double",.45,.5),("more",.45,.35)):
            est=separate(labels(notes,belief,strength,prediction,cutoff))
            scores[name]=part_metrics(ref,est)
        results.append(measured(row, scores))
    summary=summarize(results)
    save(WORK/f"timbre-{view}-{split}.json",{"summary":summary,"recordings":results})
    for name in results[0]["scores"]:
        print(view,name,json.dumps({k: summary["all"][name][k] for k in ("family_f1","instrument_f1","part_f1")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=["register","timbre","spatial"],default="register")
    parser.add_argument("--split", choices=["dev","regression"],default="dev")
    parser.add_argument("--cached",action="store_true")
    run(**vars(parser.parse_args()))
