"""Train statistical written-pulse priors on local, non-evaluation works."""

import argparse
from pathlib import Path
import re

import numpy as np

from rescore.transcriber import score_clock as clock, score_pulse
from benchmarks.pdmx import ROOT, read_shards
from benchmarks.written_auxiliary import ROOT as BSD
from benchmarks.written_eval import CACHE, WORK, beat_grid, records, reference, save
from benchmarks.written_metrics import read_reference
from benchmarks.written_notes import read_notes
from benchmarks.written_clock import reference_scale

OUTPUT = CACHE / "style"
ALT = np.array([.25,1/3,.5,2/3,.75,1,4/3,1.5,2,3,4.])
CLASSICAL = re.compile(
    r"mozart|haydn|brahms|vivaldi|\bbach\b|tchaikov|dvor|dvoř|bizet|schubert|handel|"
    r"händel|grieg|mendelssohn|wagner|mahler|borodin|verdi|berlioz|elgar|holst|"
    r"purcell|rossini|boccherini|telemann|schumann|chopin|bruckner|faur[eé]|"
    r"strauss|rimski|rimsky|corelli|pachelbel|saint.sa[eë]ns|rachmanin",
    re.I,
)


def observation(t, q, d, p, bpm, rng):
    """A statistical noise model for missing voices and short articulations."""
    if len(t) < 15 or not 24 <= bpm <= 360:
        return
    # Sample one attack for unison players.
    _, distinct = np.unique(np.round(t*100) * 128 + p, return_index=True)
    keep = distinct[rng.random(len(distinct)) < rng.uniform(.52, .88)]
    if len(keep) < 10:
        return
    onset = t[keep] + rng.normal(0, rng.uniform(.01,.03), len(keep))
    place = q[keep] + (onset-t[keep])*bpm/60 + rng.normal(0, .025, len(keep))
    length = d[keep] * rng.uniform(.45,1.02,len(keep))
    order = np.argsort(onset)
    w = rng.uniform(.35,1.,len(keep))
    return score_pulse.features(onset[order], p[keep][order], w[order], place[order],
                                length[order], bpm, ALT)


def symbolic(path, seed):
    rng = np.random.default_rng(seed)
    for record in read_shards([path]):
        composer = record.get("composer") or ""
        if not CLASSICAL.search(composer) or "beethoven" in (composer+str(record.get("title"))).lower():
            continue
        if len(record["parts"]) < 3 or not record["tempos"]:
            continue
        events = np.array([n for part in record["parts"] for line in part["lines"] for n in line])
        if len(events)<50:
            continue
        # Use only intervals with an explicit tempo, up to three per score.
        tempos = record["tempos"]
        for i in np.linspace(0,len(tempos)-1,min(len(tempos),3),dtype=int):
            first, bpm = tempos[i]
            end = tempos[i+1][0] if i+1 < len(tempos) else record["length"]
            if not 24 <= bpm <= 360:
                continue
            q, d, p = events[(events[:,0]>=first)&(events[:,0]<end)].astype(float).T
            q /= record["ticks"]
            d /= record["ticks"]
            if not len(q) or np.ptp(q)*60/bpm < 12:
                continue
            left = rng.uniform(q.min(),max(q.min(),q.max()-bpm/2))
            ids = (q>=left)&(q<=left+bpm/2)
            bpm *= rng.uniform(.9,1.1)
            yield observation(q[ids]*60/bpm, q[ids], d[ids], p[ids], bpm, rng)


def historical(path, seed):
    rng = np.random.default_rng(seed)
    ref = read_reference(path)
    t, q, d, p = np.array([[n[k] for k in ("start","quarter","duration","pitch")] for n in ref]).T
    for start in np.arange(0, t.max()-12, 24):
        keep = (t>=start)&(t<start+28)
        if keep.sum() < 30:
            continue
        # Exclude anomalous repeat boundaries and discontinuities.
        bpm = np.ptp(q[keep])/max(.1,np.ptp(t[keep]))*60
        if np.corrcoef(t[keep],q[keep])[0,1] < .98:
            continue
        yield observation(t[keep],q[keep],d[keep],p[keep],bpm,rng)


def prepare():
    from benchmarks.written_attacks import publish
    OUTPUT.mkdir(exist_ok=True,parents=True)
    paths = sorted((ROOT/"events").glob("train-*.jsonl.gz"))
    paths += sorted((BSD/"03_NoteAnnotations/Note-Level-Alignment").glob("Beethoven_Op*.csv"))
    for i,path in enumerate(paths):
        if path.suffix == ".csv" and path.name.split("-")[0] not in (
                "Beethoven_Op021","Beethoven_Op055","Beethoven_Op067"):
            continue
        target = OUTPUT / (path.stem + ".npz")
        if not target.exists():
            examples = historical if path.suffix == ".csv" else symbolic
            rows = [x for x in examples(path, i+250) if x is not None]
            if rows:
                publish(target,x=np.stack(rows))
                print(path.stem,len(rows),flush=True)


def evaluate():
    from benchmarks.written_attacks import publish
    from benchmarks.written_learn import fit
    data = {}
    for name, pattern in (("symbolic","train-*.npz"),("historical","Beethoven*.npz")):
        inputs = [np.load(p)["x"] for p in sorted(OUTPUT.glob(pattern))]
        if inputs:
            data[name] = np.concatenate(inputs)
    data["both"] = np.concatenate(list(data.values()))
    dev = []
    for r in records("train","dev"):
        b = beat_grid(r)["beats"]
        dev.append((r,read_notes(r),b,reference_scale(reference(r),b)))
    for name, x in data.items():
        y = np.tile(ALT == 1, len(x))
        params = fit(x.reshape(-1,x.shape[-1]),y,iterations=70,leaves=10)
        rows = []
        for row,notes,b,target in dev:
            prob = score_pulse.distribution(notes,b,params)
            rows.append({"id":row["id"], "split":row["split"], "true":target,
                         "scale":float(clock.SCALES[np.argmax(prob)]),"prob":prob.tolist()})
        publish(CACHE/"models"/f"style-{name}.npz", **params)
        save(WORK/f"style-{name}.json",rows)
        for split in ("train","dev"):
            group = [r for r in rows if r["split"]==split]
            print(name,len(x),split,sum(r["true"]==r["scale"] for r in group),len(group),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    if parser.parse_args().prepare:
        prepare()
    evaluate()
