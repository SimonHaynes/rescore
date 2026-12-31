"""Transcribe an orchestral recording to a sparse-tempo performing score."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import lines, score_attacks, score_clock, score_parts, score_values
from ..score import partscore
from ..score.notation import part_names
from .extract import order
from .score_clock import DIV
from .lead_sheet import _keys

WEIGHTS = Path(__file__).resolve().with_name("model") / "written-score.npz"
REVIEW_THRESHOLD = .065
ALIASES = {
    "violoncello": "cello", "french_horn": "horn", "flutes": "flute",
    "double_bass": "contrabass", "doublebass": "contrabass",
}
TITLES = {"horn":"Horn in F", "clarinet":"Clarinet in B-flat", "trumpet":"Trumpet in B-flat"}
PROGRAM_ORDER = {data[0]: i for i, data in enumerate(score_parts.ORCHESTRA.values())}


def load(path=WEIGHTS):
    if not Path(path).is_file():
        raise ValueError(f"Missing written score model at {path}. Check --score-weights or reinstall rescore.")
    with np.load(path,allow_pickle=False) as z:
        config = json.loads(str(z["config"]))
        if config.get("version") != 1:
            raise ValueError("Unsupported written score model version")
        return {
            "config":config,
            **{group:{k.split(".",1)[1]: z[k] for k in z if k.startswith(group+".")}
               for group in ("attacks","values","parts","meter","phrase")},
        }


def hear(neural, acoustic, models, *, evidence=None):
    settings = models["config"]
    result = score_attacks.posterior(neural, acoustic, models["attacks"], settings["view"])
    if evidence is not None:
        # Keep the low-cutoff second pass used during editorial listening. Never
        # admit these weaker candidates to the score just because we saved them.
        soft = score_attacks.to_notes(neural, *result, threshold=REVIEW_THRESHOLD)
        evidence["review_threshold"] = REVIEW_THRESHOLD
        evidence["weak"] = [
            {k: n[k] for k in ("start", "end", "pitch", "odds")}
            for n in soft if n["odds"] < settings["threshold"]
        ]
    return score_attacks.to_notes(neural,*result,threshold=settings["threshold"])


def instrument_evidence(notes, neural, acoustic, model, path=None, offset=0.):
    x = score_parts.register(notes)
    features = int(model["features"])
    if x.shape[1]<features:
        x = np.column_stack((x,score_parts.timbre(notes,neural,acoustic)))
    if x.shape[1]<features:
        from .score_stereo import spatial
        if path is None:
            raise ValueError("Stereo timbre model needs the original file")
        x = np.column_stack((x,spatial(path,notes,offset=offset)))
    if x.shape[1] != features:
        raise ValueError("Acoustic evidence is incompatible with the instrument model")
    return score_parts.probabilities(x,model,features,notes=notes)


def resolve_names(instruments):
    if not instruments:
        return None
    result = []
    for item in instruments:
        name = item.strip().lower().replace(" ","_")
        name = ALIASES.get(name,name)
        if name not in score_parts.ORCHESTRA:
            raise ValueError(f"Unknown written-score instrument {item!r}. Choose from "
                             + ", ".join(score_parts.NAMES))
        if name not in result:
            result.append(name)
    return result


def attribute(notes, likelihood, *, strength, doubling, allowed=None, wanted=None):
    """Pick instruments after inference on complete chains, then allow doublings."""
    if likelihood is None:
        return [dict(n,instrument=None) for n in notes]
    pitch = np.array([n["pitch"] for n in notes])
    prob = score_parts.constrain(pitch, likelihood, allowed)
    if wanted and wanted < len(score_parts.NAMES):
        votes = prob.sum(0)
        top = np.argsort(-votes)[:wanted]
        mask = np.zeros(len(votes),bool)
        mask[top] = True
        prob[:,~mask] = 0.
    posterior = score_parts.smooth(notes,prob,strength) if strength else prob
    result = []
    for i,n in enumerate(notes):
        for rank,j in enumerate(np.argsort(-posterior[i],kind="stable")[:2]):
            if rank and (prob[i,j] < doubling or n["odds"] < .5):
                continue
            confidence = float(posterior[i,j])
            result.append(dict(n, instrument=score_parts.NAMES[j], doubled=bool(rank),
                               identity=confidence))
    return result


def _staves(notes, wanted, *, player_lines):
    """Group instruments, keeping two desks separate when the texture needs it."""
    by_name = defaultdict(list)
    for note in notes:
        by_name[note["instrument"]].append(note)
    counts = {}
    for name, group in by_name.items():
        spans = [(n["start"],n["end"]) for n in group]
        counts[name] = lines.how_many(spans,limit=6 if name is None else 2)
    if wanted:
        if wanted < len(counts):
            raise ValueError("More instruments than requested staves")
        while sum(counts.values()) < wanted:
            available = [k for k,v in counts.items() if v<len(by_name[k])]
            if not available:
                break
            k = max(available,key=lambda k:len(by_name[k])/(counts[k]+1))
            counts[k]+=1
        while sum(counts.values()) > wanted:
            k = min((k for k,v in counts.items() if v>1), key=lambda k:len(by_name[k])/counts[k])
            counts[k]-=1
    for name, group in by_name.items():
        if (player_lines and wanted is None and name is not None
                and score_parts.ORCHESTRA[name][3] in ("woodwind", "brass")):
            from .desks import separate

            # Repeated detections of one written attack must not create a
            # phantom player. Unisons between different instruments survive.
            for line in separate(_unique_attacks(group)):
                yield name, line
            continue
        spans = [(n["start"],n["end"],n["pitch"]) for n in group]
        owners = lines.split(spans, counts[name])
        for j in range(counts[name]):
            chosen = [n for n,o in zip(group,owners,strict=True) if j==o]
            if chosen:
                yield name,chosen


def _unique_attacks(group):
    """Prefer the strongest detection of a pitch at each written onset."""
    unique = {}
    for n in group:
        key = (n["tick"],n["pitch"])
        if key not in unique or n["odds"] > unique[key]["odds"]:
            unique[key] = n
    return list(unique.values())


def _voices(group, *, maximum=3):
    """Keep a sustain independent of a new entry where a single voice would clip it."""
    chords = defaultdict(list)
    for note in _unique_attacks(group):
        chords[note["tick"],note["length"]].append(note.copy())
    voices = []
    for (tick,d), chord in sorted(chords.items(),key=lambda x:(x[0][0],-x[0][1])):
        def finish(line):
            return line[-1]["tick"]+line[-1]["length"]
        available = [v for v in voices if finish(v)<=tick]
        if available:
            line = available[0]
        elif len(voices)<maximum:
            line = []
            voices.append(line)
        else:
            earlier = [v for v in voices if v[-1]["tick"]<tick]
            if earlier:
                line = min(earlier,key=finish)
                at = line[-1]["tick"]
                for previous in reversed(line):
                    if previous["tick"] != at:
                        break
                    previous["length"] = tick-at
            else:
                line = min(voices,key=lambda v:abs(v[-1]["length"]-d))
                for n in chord:
                    n["length"] = line[-1]["length"]
        line.extend(sorted(chord,key=lambda n:n["pitch"]))
    return voices


def make_parts(notes, wanted, *, player_lines=False):
    """Return the editable score parts and their one-to-one audio provenance."""
    result = []
    for name, group in _staves(notes,wanted,player_lines=player_lines):
        staves = _voices(group)
        program = score_parts.ORCHESTRA[name][0] if name else 48
        output = []
        uncertain, traces = [],[]
        for i,voice in enumerate(staves):
            rendered=[]
            for j,n in enumerate(voice):
                tick, duration, pitch = n["tick"],n["length"],n["pitch"]
                rendered.append([tick,duration,pitch])
                if n["odds"] < .5 or n.get("doubled",False):
                    uncertain.append([i,j])
                traces.append({"start":n["start"], "end":n["end"], "pitch":pitch,
                               "quarter":tick/DIV, "duration":duration/DIV,
                               "instrument":name, "odds":n["odds"],
                               "identity":n.get("identity"), "doubled":n.get("doubled",False)})
            output.append(rendered)
        part = {"name": TITLES.get(name,(name or "part").title()), "program":program,
                "lines":output, "uncertain":uncertain}
        result.append((part,traces))
    parts, events = [],[]
    def position(item):
        part = item[0]
        return PROGRAM_ORDER.get(part["program"], 99), order(part)[1]
    for j,(part,source) in enumerate(sorted(result,key=position),1):
        part["id"] = f"p{j}"
        parts.append(part)
        events.extend(dict(n,part=part["id"]) for n in source)
    return parts,events


def rhythm(notes, grid, models, *, meter=None, scale=None, downbeat=None, fixed=False,
           evidence=None, neural=None):
    """Jointly infer the shared clock, onset positions and independent note values."""
    settings = models["config"]
    beats, clock = score_clock.layout(notes,grid,scale=scale,meter=meter,downbeat=downbeat,
                                      fixed=fixed,tracking=settings.get("tracking"),
                                      adaptive=settings.get("adaptive",False),meter_model=models.get("meter"),
                                      bar_penalty=settings.get("bar_penalty"),
                                      reconsider=settings.get("reconsider",False))
    bar_ticks = clock["beats"] * DIV * 4 // clock["beat_type"]
    total = clock["bars"]*bar_ticks
    ticks = score_values.positions(notes,beats,settings["grid"]).clip(0,total-3)
    if settings.get("pickup"):
        ticks=score_values.opening(notes,beats,ticks,bar_ticks)
    run = None
    if settings.get("phrasing") and not fixed:
        from . import score_phrasing

        score_phrasing.returning_tempo(clock)
        beats, ticks, run = score_phrasing.close(notes, beats, ticks, clock)
        total = clock["bars"] * bar_ticks
    if settings.get("phrase_weight"):
        from . import score_duration

        probs = score_duration.probabilities(
            notes, beats, ticks, neural, models["values"], models.get("phrase"),
            settings["phrase_weight"],
        )
    else:
        probs = score_values.probabilities(notes,beats,ticks,models["values"])
    if evidence is not None:
        evidence["attacks"] = [
            dict(n, tick=int(tick), values=[
                [int(score_values.VALUES[j]), round(float(row[j]), 5)]
                for j in np.argsort(-row)[:4]
            ])
            for n, tick, row in zip(notes, ticks, probs, strict=True)
        ]
    durations = score_values.choose(ticks,probs,total,coherent=settings.get("coherent", False))
    if run is not None:
        durations = score_phrasing.final_values(notes, ticks, durations, total, run)
    return clock, ticks, durations, run


def build(title, notes, grid, models, likelihood, *, wanted=None, instruments=None,
          meter=None, scale=None, downbeat=None, fixed=False, evidence=None, neural=None):
    """Infer notation and parts without access to annotations or a reference score."""
    if wanted is not None and not 1<=wanted<=64:
        raise ValueError("Number of parts must be between 1 and 64")
    settings = models["config"]
    clock, ticks, durations, run = rhythm(
        notes, grid, models, meter=meter, scale=scale, downbeat=downbeat, fixed=fixed,
        evidence=evidence, neural=neural,
    )
    if evidence is not None and likelihood is not None:
        for attack, row in zip(evidence["attacks"], likelihood, strict=True):
            attack["labels"] = {
                score_parts.NAMES[j]: round(float(row[j]), 5)
                for j in np.argsort(-row)[:4]
            }
    bar_ticks = clock["beats"] * DIV * 4 // clock["beat_type"]
    items = [dict(n,tick=int(t),length=int(d)) for n,t,d in zip(notes,ticks,durations,strict=True)]
    chosen = attribute(items,likelihood,strength=settings["continuity"],doubling=settings["doubling"],
                       allowed=resolve_names(instruments),wanted=wanted)
    parts,events = make_parts(chosen,wanted,player_lines=settings.get("player_lines",False))
    chroma = np.zeros((clock["bars"],12))
    for item in items:
        chroma[item["tick"]//bar_ticks,item["pitch"]%12] += item["odds"] * np.sqrt(item["length"])
    key,mode,changes = _keys(chroma,1)
    score = {**clock,"title":title,"fifths":key,"mode":mode,"changes":changes,"parts":parts}
    if settings.get("pickup"):
        # Retain the full virtual bar in the machine clock. Show a pickup only
        # for a short, clearly subdivided opening followed by complete bars.
        first=int(min(n["tick"] for n in chosen))
        pickup=bar_ticks-first
        if clock["bars"]>=3 and 0<pickup<=bar_ticks//2 and pickup%12==0:
            score["pickup_ticks"]=pickup
            score["changes"]=[dict(c,bar=c["bar"]-1) for c in changes]
            score["engraving"]=True
    if run is not None:
        adjust = 0 if "pickup_ticks" in score else 1
        score["engraving"] = True
        score["instructions"] = [[int(run[2] + adjust), "poco rit."]]
        score["fermatas"] = [clock["bars"] - 1 + adjust]
    return score,events


def transcribe(path, output, *, weights=None, wanted=None, labels=True, instruments=None,
               tracker="auto", meter=None, bpm=None, downbeat=None, scale=None):
    """Offline recording to a full score. The learned model is read only once."""
    from . import pretrained, pulse, score_features
    from .audio import RATE, decode

    if bpm is not None and not 20<=bpm<=360:
        raise ValueError("Tempo must be between 20 and 360 quarter notes per minute")
    if bpm is not None and scale is not None:
        raise ValueError("A fixed quarter-note tempo already specifies the pulse scale")
    if scale is not None and not .2<=scale<=4:
        raise ValueError("Quarter notes per pulse must be between 0.2 and 4")
    if wanted is not None and not 1<=wanted<=64:
        raise ValueError("Number of parts must be between 1 and 64")
    resolve_names(instruments)
    path,output=Path(path),Path(output)
    weights = Path(weights or WEIGHTS)
    draft = output.with_suffix(".json")
    evidence_path = output.with_suffix(".evidence.json")
    if output.suffix.lower() not in (".xml", ".musicxml"):
        raise ValueError("Choose a .musicxml or .xml output")
    targets = {p.resolve() for p in (output, draft, evidence_path)}
    if len(targets) != 3 or targets.intersection({path.resolve(), weights.resolve()}):
        raise ValueError("Choose a separate output stem for the score and evidence")
    models=load(weights)
    if not pretrained.ready():
        raise ValueError("Install the pretrained extra and cache the local Dettato weights. See docs/transcription-workflow.md")
    import torch
    torch.set_num_threads(min(3,torch.get_num_threads()))
    signal=decode(path)
    if downbeat is not None and not 0<=downbeat<len(signal)/RATE:
        raise ValueError("Downbeat must be inside the recording")
    source_hash = score_features.key(path)
    n,a,acoustic=score_features.prepare(path,signal,source_hash)
    detected=None
    if tracker!="local" and bpm is None:
        try:
            from beat_this.inference import Audio2Beats
        except ImportError:
            if tracker=="model":
                raise ValueError("Install the beats extra for the model tracker") from None
        else:
            detected=Audio2Beats()(signal,RATE)
    pulse_edges,count=pulse.grid(n,a,meter=meter[0] if meter and meter[1]==4 else None,
                                 bpm=bpm,downbeat=downbeat,detected=detected,audio=signal)
    grid={"beats":pulse_edges,"meter":count,
          "raw_downbeats":detected[1] if detected is not None else []}
    neural=pretrained.cached_maps(signal)
    tracker_name = "fixed" if bpm else "model" if detected is not None else "local"
    provenance = {"source_sha256": source_hash, "model_sha256": score_features.key(weights)}
    evidence = dict(provenance, version=1, config=models["config"], tracker=tracker_name)
    notes=hear(neural,acoustic,models,evidence=evidence)
    if not notes:
        raise ValueError("No pitched notes found")
    likelihood=instrument_evidence(notes,neural,acoustic,models["parts"],path) if labels else None
    score,events=build(path.stem,notes,grid,models,likelihood,wanted=wanted,
                       instruments=instruments,meter=meter,scale=scale,downbeat=downbeat,
                       fixed=bpm is not None,evidence=evidence,neural=neural)
    score.update(provenance)
    evidence["assignments"] = events
    output.parent.mkdir(exist_ok=True, parents=True)
    report=partscore.export(score,output)
    draft.write_text(json.dumps(score,indent=1,allow_nan=False)+"\n",encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence,allow_nan=False)+"\n",encoding="utf-8")
    return {"output":str(output),"score":str(draft),"method":"written",
            "tracker":tracker_name, "evidence":str(evidence_path), **provenance,
            "meter":f"{score['beats']}/{score['beat_type']}","bpm":score["bpm"],
            "bars":score["bars"],"tempo_marks":score["tempo_marks"],
            "quarter_notes_per_pulse":score["quarter_notes_per_pulse"],
            "detected":len(notes),"uncertain":sum(len(p["uncertain"]) for p in score["parts"]),
            "names":part_names(score["parts"]), **report}
