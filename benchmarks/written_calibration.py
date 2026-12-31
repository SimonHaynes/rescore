"""Small, audio-derived tables for grouped metrical and timing experiments."""

import argparse
import json
from collections import Counter

import numpy as np

from rescore.transcriber import score_attacks, score_clock, score_pulse
from benchmarks.written_attacks import proposals, publish
from benchmarks.written_auxiliary import available
from benchmarks.written_clock import reference_scale
from benchmarks.written_eval import CACHE, WORK, beat_grid, records, reference, save
from benchmarks.written_notes import model_path, read_notes


def describe(row):
    ref = reference(row)
    notes = read_notes(row)
    grid = beat_grid(row)
    beats = np.asarray(grid["beats"])
    at = np.array([n["start"] for n in notes])
    sec = np.array([n["end"]-n["start"] for n in notes])
    p = np.array([n["pitch"] for n in notes])
    odds = np.array([n["odds"] for n in notes])
    group, t, mass = score_clock.clusters(notes)
    place = score_clock.beat_position(t,beats)
    k, power = score_clock.subdivision(place,mass)
    start = score_clock.beat_position(at,beats)
    period = float(np.median(np.diff(beats)))
    scale = reference_scale(ref,beats)
    meter = Counter(n["time_sig"] for n in ref).most_common(1)[0][0]
    splits = np.r_[0,np.flatnonzero(np.diff(at)>.055)+1,len(at)]
    intervals = np.diff(at[splits[:-1]])
    order = np.lexsort((at,p))
    repeated = np.diff(at[order])[np.diff(p[order])==0]
    level = lambda x: np.quantile(x,[.1,.25,.5,.75,.9]) if len(x) else np.zeros(5)
    stats = np.r_[60/period,grid["meter"],k,power,score_clock.periodicity(place,mass,[.25,1/3,.5,1.5]),
                  level(sec),level(intervals),level(intervals)/period,level(repeated),
                  (repeated<.4).sum()/len(p),len(t)/len(p),level(mass),
                  score_clock.periodicity(start,odds*(p<55)),score_clock.periodicity(start,odds*(p>=67)),
                  np.std(np.diff(beats))/period]
    paths = CACHE/"pulse-evidence"
    feature = score_pulse.from_events(notes,beats)
    publish(paths/(row["id"]+".npz"),raw=stats,rank=feature,at=at,p=p,odds=odds,secs=sec,
            beats=beats,downbeats=np.array(grid["raw_downbeats"]),meter=grid["meter"],target=scale)
    data=proposals(row,"control")
    with np.load(model_path("dev")) as z:
        prob, when=score_attacks.scores(data["t"],data["features"],dict(z))
    keep = prob>=.025
    publish(CACHE/"timing"/(row["id"]+".npz"),p=data["j"][keep]+24,prob=prob[keep],at=when[keep],
            ref=np.array([[n["start"],n["end"],n["pitch"]] for n in ref]))
    return {k:row[k] for k in ("id","symphony","split")} | {
        "level":scale,"meter":meter,"legacy":score_clock.pulse_scale(notes,beats,grid["meter"]),
        "grid_meter":grid["meter"],"bpm":60/period,"estimated_subdivision":k}


def run(full):
    rows=records("train","dev")+list(available(full))
    reports=[]
    for i,row in enumerate(rows):
        path=CACHE/"pulse-evidence"/(row["id"]+".json")
        if path.exists():
            item=json.loads(path.read_text())
        else:
            item=describe(row)
            save(path,item)
        reports.append(item)
        if i%10==0:
            print(i,len(rows),flush=True)
    save(WORK/("levels-full.json" if full else "levels.json"),reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    run(**vars(parser.parse_args()))
