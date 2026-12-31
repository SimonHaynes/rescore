"""Package local models and measure the actual printed MusicXML, one clip at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rescore.score import partscore
from rescore.transcriber import written
from benchmarks import written_timbre, written_values, written_xml
from benchmarks.written_attacks import publish
from benchmarks.written_eval import (
    CACHE, WORK, beat_grid, maps, measured, records, reference, save, summarize,
)
from benchmarks.written_metrics import written_metrics
from benchmarks.written_notes import read_notes
from benchmarks.written_parts import part_metrics
from benchmarks.written_symbolic import symbolic


def package(dest, stage="dev", timbre="timbre", *, threshold=.28, doubling=.35, continuity=.45, tracking=None,
            attack="control", value="context", grid="joint", part_stage=None, attack_stage=None,
            classifier=None, adaptive=False, neural_weight=.5, meter_model=None, bar_penalty=None,
            reconsider=False, pickup=False, coherent=False, phrasing=False, value_grid=None,
            phrase_model=None, phrase_weight=.75, player_lines=False):
    config = {"version":1, "stage":stage, "view":attack, "grid":grid,
              "threshold":threshold,"continuity":continuity,"doubling":doubling,"timbre":timbre}
    if tracking is not None:
        config["tracking"]=tracking
    if adaptive:
        config["adaptive"]=True
    if classifier:
        config["classifier"]=Path(classifier).stem
        config["neural_weight"]=neural_weight
    if meter_model:
        config["meter_model"]=Path(meter_model).stem
    if bar_penalty is not None:
        config["bar_penalty"]=float(bar_penalty)
    if reconsider:
        config["reconsider"]=True
    if pickup:
        config["pickup"]=True
    if coherent:
        config["coherent"]=True
    if phrasing:
        config["phrasing"]=True
    if player_lines:
        config["player_lines"]=True
    if phrase_model:
        if not 0 < phrase_weight <= 1:
            raise ValueError("Expected a positive phrase weight of at most one")
        config["phrase_weight"] = phrase_weight
    data = {"config":json.dumps(config,sort_keys=True)}
    if phrase_model:
        with np.load(phrase_model, allow_pickle=False) as z:
            data.update({"phrase."+k:z[k] for k in z.files})
    if meter_model:
        with np.load(meter_model,allow_pickle=False) as z:
            data.update({"meter."+k:z[k] for k in z.files})
    for name,path in [
        ("attacks",CACHE/"models"/f"attacks-{attack}-{attack_stage or stage}.npz"),
        ("values",written_values.model_path(stage,value,value_grid or grid)),
        ("parts",written_timbre.model_path(timbre,part_stage or stage)),
    ]:
        with np.load(path,allow_pickle=False) as z:
            for k in z.files:
                data[f"{name}.{k}"]=z[k]
    if classifier:
        with np.load(classifier,allow_pickle=False) as z:
            if int(z["context"]) not in (0, 2) or len(z["mean"])!=int(data["parts.features"]):
                raise ValueError("Incompatible instrument classifier")
            data.update({"parts."+k:z[k] for k in z.files})
            data["parts.neural_weight"]=neural_weight
    publish(dest, **data)
    return written.load(dest)


def diagnostics(ref, events):
    return {**written_metrics(ref, events), **part_metrics(ref, events), **symbolic(ref, events)}


def process(row, folder, models, *, save_score=True):
    mode=models["config"]
    notes=read_notes(row,mode["view"],mode["threshold"],models["attacks"])
    x=written_timbre.features(row,notes,mode["timbre"])
    model=models["parts"]
    from rescore.transcriber.score_parts import probabilities
    p=probabilities(x,model,int(model["features"]),notes=notes)
    neural = maps(row) if mode.get("phrase_weight") else None
    score,events=written.build(row["id"],notes,beat_grid(row),models,p,neural=neural)
    path=folder/(row["id"]+".musicxml")
    path.parent.mkdir(exist_ok=True,parents=True)
    report=partscore.export(score,path)
    audit=written_xml.audit(path,score)
    if audit["errors"]:
        raise ValueError(f"{row['id']}: {audit['errors'][:3]}")
    printed=written_xml.read_back(path,score,events)
    ref=reference(row)
    metrics={"draft":diagnostics(ref,events),"xml":diagnostics(ref,printed),
             "notation":{"retained":100*audit["exact_fraction"],"parts":audit["parts"],
                         "tempo_marks":audit["printed_tempo_marks"],"snapped":report["snapped"],
                         "ties":audit["ties"],"short_rests":audit["short_rests"],
                         "tuplets":audit["tuplet_notes"],"warnings":len(audit["warnings"])}}
    if save_score:
        save(path.with_suffix(".json"),score)
    else:
        path.unlink()
    return measured(row,metrics) | {"clock":{k:score[k] for k in (
        "beats","beat_type","bpm","bars","quarter_notes_per_pulse","tempo_marks")},
        "audit_warnings":audit["warnings"][:10]}


def evaluate(split, tag, weights, *, limit=None, resume=False):
    models=written.load(weights)
    folder=WORK/"drafts"/tag
    digest=hashlib.sha256(Path(weights).read_bytes())
    for path in sorted([*Path("rescore/transcriber").glob("score_*.py"), Path("rescore/transcriber/written.py"),
                        Path("rescore/transcriber/desks.py"),
                        *Path("rescore/score").glob("*.py"), *Path("benchmarks").glob("written*.py")]):
        digest.update(path.read_bytes())
    version=digest.hexdigest()
    rows=records(split)
    if split == "transfer":
        rows.sort(key=lambda r:r["seconds"])
    rows=rows[:limit]
    result=[]
    for i,row in enumerate(rows,1):
        dest=folder/(row["id"]+".metrics.json")
        if resume and dest.is_file():
            item=json.loads(dest.read_text())
            if item["version"]==version:
                result.append(item)
                continue
        print(f"{i}/{len(rows)} {row['id']}",flush=True)
        item=process(row,folder,models)
        item["version"]=version
        save(dest,item)
        result.append(item)
    summary=summarize(result)
    save(WORK/f"pipeline-{tag}.json",{"summary":summary,"recordings":result,
                                     "config":models["config"], "version":version})
    for k,v in summary.items():
        print(k, {m:v["xml"][m] for m in ("onset_f1","joint_f1","spacing_f1","instrument_f1","part_f1")},
              "retained",v["notation"]["retained"], "warnings",v["notation"]["warnings"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=["train","dev","regression","transfer"],default="dev")
    parser.add_argument("--tag",required=True)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--timbre",choices=["register","timbre","spatial"],default="timbre")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    weights=args.weights
    if weights is None:
        weights=WORK/"models"/(args.tag+".npz")
        stage="dev" if args.split in ("dev","train") else "regression"
        package(weights,stage,args.timbre)
    evaluate(args.split,args.tag,weights,limit=args.limit,resume=args.resume)


if __name__=="__main__":
    main()
