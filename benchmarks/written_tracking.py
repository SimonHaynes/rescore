"""Diagnose cumulative beat slips separately from recognition and notation."""

import argparse
import json
from collections import Counter

import numpy as np

from rescore.transcriber import score_clock as clock, score_tracking, written
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import WORK,beat_grid,measured,records,reference,save,summarize
from benchmarks.written_notes import read_notes


def compare(beats, t,q):
    """Diagnostic over reference attack positions, with one free pickup offset."""
    positions=clock.beat_position(t,beats)
    shift=positions-q
    mode=Counter(np.round(shift*4).astype(int)).most_common(1)[0][0]/4
    residual = abs(shift-mode)
    # Compare local changes after several seconds, including rests.
    j=np.searchsorted(t,t+3.5).clip(0,len(t)-1)
    keep=j>np.arange(len(t))
    return {
        "in_phase":float(100*np.mean(residual<=.16)),
        "stable":float(100*np.mean(abs(shift[keep]-shift[j[keep]])<.24)) if keep.any() else 0.,
        "drift":float(np.ptp(shift)),
        "path":int(len(beats)-1),
    }


def run(split,limit):
    rows = list(available()) if split=="auxiliary" else records(split)
    if split=="transfer":
        rows.sort(key=lambda r:r["seconds"])
    models=written.load(WORK/"models/dev-v2.npz")
    results=[]
    for row in rows[:limit]:
        grid,notes=beat_grid(row),read_notes(row,params=models["attacks"])
        _,times,mass=clock.clusters(notes)
        scale=clock.pulse_scale(notes,grid["beats"],grid["meter"])
        guide=clock.retime(grid["beats"],scale)
        estimates={"base":guide,
                   "both":score_tracking.track(times,mass,guide),
                   "weak":score_tracking.track(times,mass,guide,adhesion=.15,anchor=.28),
                   "firm":score_tracking.track(times,mass,guide,adhesion=.9,anchor=.9)}
        ref=reference(row)
        at=np.array(sorted(set((n["start"],n["quarter"]) for n in ref)))
        scores = {key:compare(clock.refine(b,times,mass),*at.T) for key,b in estimates.items()}
        results.append(measured(row,scores))
        if split=="transfer":
            print(row["id"],[(k,round(v["in_phase"],1),round(v["stable"],1),v["path"]) for k,v in scores.items()],flush=True)
    summary=summarize(results)
    save(WORK/f"tracking-{split}.json",{"summary":summary,"recordings":results})
    print(split,json.dumps(summary["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["train","dev","auxiliary","transfer"])
    parser.add_argument("--limit",type=int)
    run(**vars(parser.parse_args()))
