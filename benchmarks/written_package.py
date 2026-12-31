"""Assemble the selected acoustic, clock, notation and part models in a single archive."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.written_attacks import publish
from benchmarks.written_eval import CACHE
from benchmarks.written_meter import MODEL
from benchmarks.written_pipeline import package


def combine(files, dest):
    """Average predictions across initialisations without mixing their hidden units."""
    members=[]
    for file in files:
        with np.load(file, allow_pickle=False) as f:
            members.append(dict(f))
    data={}
    for k, v in members[0].items():
        if k.startswith("g_"):
            data[k] = np.stack([m[k] for m in members])
        else:
            for m in members:
                np.testing.assert_array_equal(m[k], v)
            data[k] = v
    publish(dest, **data)
    return dest


def assemble(dest, *, refit=False, seeds=(19,), epochs=8, **options):
    """Package the v13 recipe and optional later passes from fitted components."""
    directory=CACHE/"models"
    fit = "refit" if refit else "dev"
    choices=[directory/f"instrument-context-{fit}-{seed}-{epochs}.npz" for seed in seeds]
    net = choices[0] if len(choices)==1 else combine(
        choices,directory/("context-"+fit+"-"+"-".join(map(str,seeds))+f"-{epochs}.npz"))
    settings=dict(stage=f"concert-{fit}",attack_stage="regression" if refit else "dev",
                  timbre="spatial",tracking=.25,adaptive=True,classifier=net,neural_weight=.65,
                  doubling=.38,continuity=.25,meter_model=MODEL,bar_penalty=4.5,
                  reconsider=True,pickup=True,coherent=True,grid="simple",value_grid="joint",
                  phrasing=True)
    settings.update(options)
    return package(dest,**settings)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New archive path")
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--seeds",type=int,nargs="+",default=(19,))
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--phrase-model", type=Path, help="Fitted written_duration archive")
    parser.add_argument("--phrase-weight", type=float, default=.75)
    parser.add_argument("--player-lines", action="store_true",
                        help="Assign individual wind and brass players on the written clock")
    args=parser.parse_args()
    model=assemble(args.output,refit=args.refit,seeds=args.seeds,epochs=args.epochs,
                   phrase_model=args.phrase_model, phrase_weight=args.phrase_weight,
                   player_lines=args.player_lines)
    print(args.output,model["config"])
