import csv
import json
import wave

from benchmarks.written_corpus import check_manifest, recordings, write_manifest


def _wav(path, seconds=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * (8000 * seconds))


def test_recordings_maps_bsed_and_bsd_rows(tmp_path):
    bsed_audio = tmp_path / "BSED_1.0/02_Audio/wav_44100_440Hz/BSED-11_2_Beethoven_Op067-01_Blomstedt1977.wav"
    bsed_ref = tmp_path / "BSED_1.0/03_NoteAnnotations/Note-Level-Alignment/BSED-11_2_Beethoven_Op067-01_Blomstedt1977.csv"
    _wav(bsed_audio)
    bsed_ref.parent.mkdir(parents=True, exist_ok=True)
    bsed_ref.write_text("pitch;start_sec;end_sec;instrument\n60;0;1;Flute\n")

    bsd_audio = tmp_path / "BSD_public_domain/02_Audio/wav_44100/Beethoven_Op021-02_Nowlin2019.wav"
    bsd_ref = tmp_path / "BSD_public_domain/03_NoteAnnotations/Note-Level-Alignment/Beethoven_Op021-02_Nowlin2019.csv"
    _wav(bsd_audio, 3)
    bsd_ref.parent.mkdir(parents=True, exist_ok=True)
    bsd_ref.write_text("pitch;start_sec;end_sec;instrument\n60;0;1;Flute\n")
    manifest = tmp_path / "BSD_public_domain/manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["symphony", "movement", "audio", "notes_csv", "duration_seconds"])
        writer.writeheader()
        writer.writerow({"symphony": 1, "movement": 2, "audio": "02_Audio/wav_44100/Beethoven_Op021-02_Nowlin2019.wav", "notes_csv": "03_NoteAnnotations/Note-Level-Alignment/Beethoven_Op021-02_Nowlin2019.csv", "duration_seconds": "3.0"})

    rows = recordings(tmp_path)
    assert [r["id"] for r in rows] == ["BSED-11_2_Beethoven_Op067-01_Blomstedt1977", "Beethoven_Op021-02_Nowlin2019"]
    bsed, bsd = rows
    assert (bsed["dataset"], bsed["split"], bsed["symphony"], bsed["passage"]) == ("bsed", "train", 5, "BSED-11")
    assert bsed["seconds"] == 2 and not bsed["synthetic"]
    assert (bsd["dataset"], bsd["split"], bsd["symphony"], bsd["passage"]) == ("bsd", "transfer", 1, "Op021-02")
    assert bsd["seconds"] == 3 and not bsd["synthetic"]
    assert bsed["reference"].endswith("BSED-11_2_Beethoven_Op067-01_Blomstedt1977.csv")


def test_manifest_write_and_hash_check(tmp_path):
    root = tmp_path / "data"
    audio = root / "BSED_1.0/02_Audio/wav_44100_440Hz/BSED-01_5_Beethoven_Op021-01_Synth.wav"
    reference = root / "BSED_1.0/03_NoteAnnotations/Note-Level-Alignment/BSED-01_5_Beethoven_Op021-01_Synth.csv"
    _wav(audio, 1)
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text("pitch;start_sec;end_sec;instrument\n60;0;1;Flute\n")
    (root / "BSD_public_domain").mkdir(parents=True)
    with (root / "BSD_public_domain/manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["symphony", "movement", "audio", "notes_csv", "duration_seconds"])
        writer.writeheader()

    output = tmp_path / "corpus.json"
    payload = write_manifest(output, root)
    assert payload["version"] == 1
    assert payload["counts"]["total"] == 1
    assert payload["recordings"][0]["synthetic"] is True
    check_manifest(output, root)
    saved = json.loads(output.read_text())
    assert saved["recordings"][0]["audio_sha256"]

    reference.write_text("changed\n")
    try:
        check_manifest(output, root)
    except ValueError as error:
        assert "differs" in str(error)
    else:
        raise AssertionError("changed source should invalidate manifest")
