"""Prepare the long-form inputs without decoding or reading any scores."""

import time

from rescore.transcriber import score_features
from rescore.transcriber.audio import decode
from benchmarks.written_eval import records

if __name__ == "__main__":
    started=time.monotonic()
    for row in sorted(records("transfer"),key=lambda r:r["seconds"]):
        path=row["audio"]
        if score_features.key(path)!=row["audio_sha256"]:
            raise ValueError(f"Audio differs from the manifest: {path}")
        print("start",row["id"],flush=True)
        n,a,x=score_features.prepare(path,decode(path),row["audio_sha256"])
        print("saved",row["id"],x.shape,round(time.monotonic()-started,1),flush=True)
        del n,a,x
