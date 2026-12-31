"""Audit local beat spacing, cumulative slips and bar position from saved score clocks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rescore.transcriber import score_clock
from benchmarks.written_eval import WORK, measured, records, save, summarize


def accents(row):
    """Times and unfolded quarter positions at annotated attacks, including pickups."""
    offset = row.get("start",0)
    stop = offset + row["seconds"] if row["split"] == "auxiliary" else np.inf
    samples = {}
    with Path(row["reference"]).open(encoding="utf-8-sig",newline="") as f:
        for raw in csv.DictReader(f,delimiter=";"):
            t = float(raw["start_sec"])
            if not offset <= t < stop:
                continue
            if not 24 <= int(raw["pitch"]) <= 99 or raw["instrument"]=="Timpani":
                continue
            q = float(raw["start_quarter"])
            if q in samples:
                continue
            num,den = map(int,raw["time_sig"].split("/"))
            length = 4*num/den
            phase = round((float(raw["start_meas"])%1)*length*48)/48%length
            samples[q]=(t-offset,q,phase,num,den)
    if not samples:
        raise ValueError(f"No attack positions in {row['id']}")
    return np.array(sorted(samples.values()))


def metrics(observation, beat_seconds, signature, *, unit=1):
    """Use one vote per distinct written attack, with no choice of pickup for bars."""
    t,q,phase,num,den=observation.T
    guess=score_clock.beat_position(t,beat_seconds)*unit
    diff=guess-q
    # A single offset may compensate for a leading rest on the pulse tests.
    shift=Counter(np.round(diff*4).astype(int)).most_common(1)[0][0]/4
    close=np.abs(diff-shift) <= .13
    j=np.searchsorted(t,t+3.5)
    valid=j<len(t)
    stable=np.abs(diff[valid]-diff[j[valid]])<=.22
    denom=4*num/den
    error=(guess-phase+denom/2)%denom-denom/2
    correct=(num==signature[0])&(den==signature[1])
    return {
        "meter":float(100*np.mean(correct)),
        "bar_phase":float(100*np.mean(correct&(abs(error)<=.13))),
        "in_phase":float(100*np.mean(close)),
        "stable":float(100*np.mean(stable)) if np.any(valid) else 0.,
        "drift_quarters":float(np.ptp(diff)),
        "best_shift":float(shift),
    }


def from_score(observation,score):
    signature=(score["beats"],score.get("beat_type",4))
    edges=score["origin"]+np.r_[0.,np.cumsum(score["beat_durations"])]
    return metrics(observation,edges,signature,unit=4/signature[1])


def run(split,tag):
    rows=records(split)
    stats=[]
    for row in rows:
        path=WORK/"drafts"/tag/(row["id"]+".json")
        if not path.exists():
            continue
        score=json.loads(path.read_text())
        observation=accents(row)
        result=from_score(observation,score)
        stats.append(measured(row,{"clock":result}))
        expected=Counter(map(tuple,observation[:,3:].astype(int))).most_common(1)[0][0]
        print(row["id"][:10] if split!="transfer" else row["id"][10:18],
              f"{expected[0]}/{expected[1]}",f"{score['beats']}/{score['beat_type']}",
              *np.round(list(result.values())[1:],2),flush=True)
    summary=summarize(stats)
    print(json.dumps(summary["all"]),flush=True)
    save(WORK/f"alignment-{tag}.json",{"summary":summary,"recordings":stats})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",required=True)
    parser.add_argument("--split",choices=["dev","train","transfer","regression"],default="dev")
    run(**vars(parser.parse_args()))
