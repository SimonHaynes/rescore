"""PDMX (Zenodo 15571083, CC-BY-4.0) to compact symbolic event shards. Archives are untrusted."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
import tarfile
import unicodedata
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path.home() / ".cache/rescore/pdmx"
URL = "https://zenodo.org/records/15571083/files/{}?download=1"
FILES = {
    "PDMX.csv": "30392ccf38bb63ce70e7afae70f9c88c",
    "subset_paths.tar.gz": "092eee416ece8060f77d08575b94a43d",
    "mxl.tar.gz": "49ffd75ecf5489c0be6d41182eb11ff7",
}
TICKS = 24
SHARD = 1000
CAP = 30_000
LIMIT = 50 * 1024 * 1024
STEPS = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
WINDOW, SAMPLE, COMMON, SHARED = 12, 4, 20, 16


class Skip(Exception):
    pass


def download(root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = root / name
        if not path.exists() or md5sum(path) != md5:
            cmd = ["curl", "-fL", "-C", "-", "--retry", "8", "--retry-delay", "10"]
            subprocess.run([*cmd, "-o", str(path), URL.format(name)], check=False)
        if md5sum(path) != md5:
            raise SystemExit(f"{name}: md5 mismatch (rerun to resume, or delete it)")
        print(name, "ok", flush=True)


def md5sum(path):
    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "md5").hexdigest()


def member_name(name):
    return name.removeprefix("./")


def select(root=ROOT, many=18_000, few=17_000):
    """Return {mxl member: (rank, id, title, composer)}; over-selects for parse losses."""
    csv.field_size_limit(10**9)
    steps = ["rows", "no licence conflict", "deduplicated", "valid", ">=16 bars"]
    steps.append("2+ tracks or piano")
    count, pools = Counter(), ([], [])
    with open(root / "PDMX.csv", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            tracks = [int(t) for t in row["tracks"].split("-") if t.isdigit()]
            n = int(row["n_tracks"] or 0)
            keep = [
                True,
                row["subset:no_license_conflict"] == "True",
                row["subset:deduplicated"] == "True",
                row["subset:all_valid"] == "True",
                number(row["song_length.bars"]) >= 16,
                n >= 2 or any(t < 8 for t in tracks),
            ]
            for step, ok in zip(steps, keep):
                if not ok:
                    break
                count[step] += 1
            if not all(keep):
                continue
            ratings, rating = number(row["n_ratings"]), number(row["rating"])
            score = (
                row["is_rated"] == "True",
                (rating * ratings + 4.0 * 5) / (ratings + 5) if ratings else 0,
                n >= 2,
                number(row["n_favorites"]),
                number(row["n_views"]),
            )
            meta = (
                member_name(row["mxl"]),
                clean(row["title"]) or clean(row["song_name"]),
                clean(row["composer_name"]),
            )
            pools[n < 3].append((score, meta))
    for step in steps:
        print(f"{step}: {count[step]}")
    print(f"3+ tracks: {len(pools[0])}, fewer: {len(pools[1])}")
    chosen = []
    for pool, cap in zip(pools, (many, few)):
        pool.sort(key=lambda x: (x[0], x[1][0]), reverse=True)
        chosen += pool[:cap]
    chosen.sort(key=lambda x: (x[0], x[1][0]), reverse=True)
    print(f"candidates: {len(chosen)}")
    return {
        m: (rank, Path(m).stem, title, composer)
        for rank, (_, (m, title, composer)) in enumerate(chosen)
    }


def number(value):
    try:
        result = float(value)
    except ValueError:
        return 0.0
    return result if math.isfinite(result) else 0.0


def clean(value):
    return "" if value in ("NA", None) else value.strip()


def read_mxl(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            sizes = {i.filename: i.file_size for i in z.infolist()}
            name = None
            if "META-INF/container.xml" in sizes:
                if sizes["META-INF/container.xml"] > 100_000:
                    raise Skip("too_large")
                box = safe_xml(z.read("META-INF/container.xml"))
                for node in box.iter():
                    if node.tag.endswith("rootfile"):
                        name = node.get("full-path")
                        break
            if name not in sizes:
                name = next(
                    (
                        n
                        for n in sizes
                        if n.lower().endswith((".xml", ".musicxml"))
                        and not n.startswith("META-INF")
                    ),
                    None,
                )
            if name is None:
                raise Skip("no_xml")
            if sizes[name] > LIMIT:
                raise Skip("too_large")
            with z.open(name) as fp:
                xml = fp.read(LIMIT + 1)
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError):
        raise Skip("bad_zip") from None
    if len(xml) > LIMIT:
        raise Skip("too_large")
    return xml


def safe_xml(data):
    # ElementTree never fetches external entities; refusing declarations also stops expansion.
    if b"<!ENTITY" in data or b"<\0!\0E\0" in data:
        raise Skip("entity")
    try:
        return ElementTree.fromstring(data)
    except (ElementTree.ParseError, ValueError, LookupError):
        raise Skip("bad_xml") from None


def part_list(score):
    info = {}
    for item in score.iterfind("part-list/score-part"):
        midi = item.find("midi-instrument")
        program, channel = None, None
        if midi is not None:
            value = midi.findtext("midi-program")
            channel = midi.findtext("midi-channel")
            if value and value.strip().isdigit() and 1 <= int(value) <= 128:
                program = int(value) - 1
        name = (item.findtext("part-name") or "").strip()
        info[item.get("id")] = (name, program, channel == "10")
    return info


def meter_of(time):
    pairs = [
        (sum(int(x) for x in b.text.split("+")), int(t.text))
        for b, t in zip(time.findall("beats"), time.findall("beat-type"))
    ]
    if not pairs:
        return None
    den = math.lcm(*(d for _, d in pairs))
    return sum(n * den // d for n, d in pairs), den


def concert_key(fifths, transpose):
    chromatic, diatonic, _ = transpose
    if diatonic is None:
        shift = (7 * chromatic + 6) % 12 - 6
    else:
        shift = 7 * chromatic - 12 * diatonic
    result = fifths + shift
    return result - 12 if result > 7 else result + 12 if result < -7 else result


def read_part(part):
    """One dict per measure: notes and marks at offsets (quarters) from the barline."""
    divisions, transposes, tabs, measures = None, {}, set(), []
    for measure in part.findall("measure"):
        cursor = longest = onset = Fraction(0)
        notes, meters, keys, tempos = [], [], [], []
        for node in measure:
            tag = node.tag
            if tag == "note":
                if node.find("grace") is not None:
                    continue
                length = duration(node, divisions)
                if node.find("chord") is None:
                    onset = cursor
                    cursor += length
                    longest = max(longest, cursor)
                pitch = node.find("pitch")
                if pitch is None or node.find("cue") is not None:
                    continue
                staff = int(node.findtext("staff") or 1)
                shift = transposes.get(staff, transposes.get(0, (0, None, 0)))
                midi = (
                    12 * (int(pitch.findtext("octave")) + 1)
                    + STEPS[pitch.findtext("step").strip()]
                    + round(float(pitch.findtext("alter") or 0))
                    + shift[0]
                    + 12 * shift[2]
                )
                if not 0 <= midi <= 127:
                    raise Skip("pitch_range")
                ties = {t.get("type") for t in node.findall("tie")}
                voice = (node.findtext("voice") or "1").strip()
                notes.append(
                    (onset, length, midi, (staff, voice), "start" in ties, "stop" in ties)
                )
            elif tag == "backup":
                cursor -= duration(node, divisions)
                if cursor < 0:
                    # tolerate divisions rounding, nothing more
                    if cursor < Fraction(-1, TICKS):
                        raise Skip("negative_cursor")
                    cursor = Fraction(0)
            elif tag == "forward":
                cursor += duration(node, divisions)
                longest = max(longest, cursor)
            elif tag == "attributes":
                if node.findtext("divisions"):
                    divisions = Fraction(node.findtext("divisions").strip())
                for t in node.findall("transpose"):
                    diatonic = t.findtext("diatonic")
                    transposes[int(t.get("number") or 0)] = (
                        round(float(t.findtext("chromatic") or 0)),
                        None if diatonic is None else int(diatonic),
                        int(t.findtext("octave-change") or 0),
                    )
                for clef in node.findall("clef"):
                    if clef.findtext("sign") == "TAB":
                        tabs.add(int(clef.get("number") or 1))
                time = node.find("time")
                if time is not None and meter_of(time):
                    meters.append((cursor, *meter_of(time)))
                key = node.find("key")
                if key is not None and key.findtext("fifths") is not None:
                    shift = transposes.get(0, transposes.get(1, (0, None, 0)))
                    mode = (key.findtext("mode") or "").strip() or None
                    fifths = concert_key(int(key.findtext("fifths")), shift)
                    keys.append((cursor, fifths, mode))
            elif tag in ("direction", "sound"):
                for sound in [node] if tag == "sound" else node.findall("sound"):
                    tempo = number(sound.get("tempo") or "")
                    if tempo > 0:
                        offset = duration_text(node.findtext("offset"), divisions)
                        tempos.append((max(cursor + offset, 0), round(tempo, 3)))
        measures.append(
            dict(length=longest, notes=notes, meters=meters, keys=keys, tempos=tempos)
        )
    if tabs and any(n[3][0] not in tabs for m in measures for n in m["notes"]):
        for m in measures:
            m["notes"] = [n for n in m["notes"] if n[3][0] not in tabs]
    return measures


def duration_text(text, divisions):
    if not text:
        return Fraction(0)
    if not divisions:
        raise Skip("no_divisions")
    return Fraction(text.strip()) / divisions


def duration(node, divisions):
    value = duration_text(node.findtext("duration"), divisions)
    if value < 0:
        raise Skip("negative_duration")
    return value


def merge_ties(measures, starts):
    lines, open_ties = {}, {}
    for start, measure in zip(starts, measures):
        for offset, length, midi, line, begins, ends in sorted(
            measure["notes"], key=lambda n: n[0]
        ):
            onset = start + offset
            note = None
            if ends:
                waiting = open_ties.get(midi, [])
                fits = [i for i, (_, n) in enumerate(waiting) if n[0] + n[1] == onset]
                if fits:
                    best = next((i for i in fits if waiting[i][0] == line), fits[0])
                    note = waiting.pop(best)[1]
                    note[1] += length
            if note is None:
                note = [onset, length, midi]
                lines.setdefault(line, []).append(note)
            if begins:
                open_ties.setdefault(midi, []).append((line, note))
    return lines


def parse(data):
    """Parse MusicXML bytes to the piece dict (without metadata)."""
    score = safe_xml(data)
    if score.tag != "score-partwise":
        raise Skip("not_partwise")
    info = part_list(score)
    parts = []
    try:
        for part in score.findall("part"):
            name, program, percussion = info.get(part.get("id"), ("", None, False))
            if not percussion:
                parts.append((name, program, read_part(part)))
    except Skip:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
        raise Skip("malformed") from None
    parts = [p for p in parts if any(m["notes"] for m in p[2])]
    if not parts:
        raise Skip("no_pitched_notes")
    if len({len(p[2]) for p in parts}) != 1:
        raise Skip("measure_count")
    starts, position, nominal = [], Fraction(0), None
    meters, keys, tempos = {}, {}, {}
    for measures in zip(*(p[2] for p in parts)):
        for m in measures:
            for offset, num, den in m["meters"]:
                if num > 0 and den > 0:
                    meters.setdefault(position + offset, (num, den))
                    if not offset:
                        nominal = Fraction(4 * num, den)
        lengths = [m["length"] for m in measures]
        length = max(lengths)
        if nominal and length > nominal + Fraction(1, TICKS):
            if any(abs(x - nominal) <= Fraction(1, TICKS) for x in lengths):
                raise Skip("overfull_measure")
        length = length or nominal
        if not length:
            raise Skip("empty_measure")
        for m in measures:
            for offset, fifths, mode in m["keys"]:
                keys.setdefault(position + offset, (fifths, mode))
            for offset, qpm in m["tempos"]:
                tempos.setdefault(position + offset, (qpm,))
        starts.append(position)
        position += length

    def tick(x):
        return round(x * TICKS)

    def changes(table):
        out = []
        for at, value in sorted(table.items()):
            if not out or out[-1][1:] != list(value):
                out.append([tick(at), *value])
        return out

    result = []
    for name, program, measures in parts:
        lines = []
        for _, notes in sorted(merge_ties(measures, starts).items()):
            line = sorted(
                [tick(on), tick(on + d) - tick(on), p]
                for on, d, p in notes
                if tick(on + d) > tick(on)
            )
            if line:
                lines.append(line)
        if lines:
            result.append(dict(name=name, program=program, lines=lines))
    if not result:
        raise Skip("no_pitched_notes")
    return dict(
        ticks=TICKS,
        length=tick(position),
        bars=[tick(x) for x in starts],
        meters=changes(meters),
        keys=changes(keys),
        tempos=changes(tempos),
        parts=result,
    )


def is_piano(part):
    if part["program"] is None:
        return "piano" in part["name"].lower()
    return part["program"] < 8


def top_line(line):
    top = {}
    for onset, _, pitch in line:
        top[onset] = max(pitch, top.get(onset, 0))
    return sorted(top.items())


def fingerprint(piece):
    """Sampled hashes of 12-note windows: intervals and quantised onset-gap ratios."""
    lines = [top_line(line) for p in piece["parts"] for line in p["lines"]]
    lines = [x for x in lines if len(x) >= WINDOW]
    if not lines:
        return []
    picked = [lines[0], max(lines, key=lambda x: sum(p for _, p in x) / len(x))]
    picked += sorted(lines, key=len, reverse=True)[:2]
    found = set()
    for line in picked:
        onset, pitch = np.array(line).T
        steps = np.diff(pitch)
        gaps = np.diff(onset)
        ratios = np.clip(np.round(2 * np.log2(gaps[1:] / gaps[:-1])), -8, 8)
        a, b = steps.astype(np.int8), ratios.astype(np.int8)
        for i in range(len(a) - WINDOW + 2):
            window = a[i : i + WINDOW - 1]
            # scales, ostinati and repeated notes say nothing about identity
            if len(set(window.tolist())) < 5:
                continue
            raw = window.tobytes() + b[i : i + WINDOW - 2].tobytes()
            digest = hashlib.blake2b(raw, digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            if value % SAMPLE == 0:
                found.add(value)
    return sorted(found)


def convert(job):
    data, (rank, ident, title, composer) = job
    try:
        piece = parse(read_mxl(data))
        if len(piece["bars"]) < 16:
            raise Skip("under_16_bars")
        parts = piece["parts"]
        if len(parts) > 24:
            raise Skip("over_24_parts")
        if len(parts) < 2 and not is_piano(parts[0]):
            raise Skip("single_non_piano_part")
    except Skip as e:
        return dict(id=ident, skip=str(e))
    except (RecursionError, MemoryError, OverflowError):
        return dict(id=ident, skip="resource_limit")
    head = dict(id=ident, title=title, composer=composer, group="")
    return head | piece | dict(_rank=rank, _fp=fingerprint(piece))


def write_shard(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=5) as fp:
        for record in records:
            fp.write(record if isinstance(record, str) else dumps(record))
    temp.replace(path)


def dumps(record):
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"


def read_shards(paths):
    for path in sorted(paths):
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            for line in fp:
                yield json.loads(line)


def extract(chosen, root=ROOT, workers=4):
    """One sequential pass over the tar; every 1000 results become a checkpoint."""
    out = root / "parsed"
    done = {r["id"] for r in read_shards(out.glob("part-*.jsonl.gz"))}
    todo = {m: v for m, v in chosen.items() if v[1] not in done}
    print(f"already parsed: {len(done)}, to parse: {len(todo)}", flush=True)
    if not todo:
        return
    index = len(list(out.glob("part-*.jsonl.gz")))
    pending, buffer, total = deque(), [], 0

    def drain(limit):
        nonlocal index, total
        while len(pending) > limit:
            buffer.append(dumps(pending.popleft().result()))
            if len(buffer) == SHARD:
                write_shard(out / f"part-{index:05d}.jsonl.gz", buffer)
                index, total = index + 1, total + SHARD
                buffer.clear()
                print(f"parsed {total}", flush=True)

    with ProcessPoolExecutor(workers) as pool, tarfile.open(
        root / "mxl.tar.gz", "r|gz"
    ) as tar:
        for member in tar:
            meta = todo.pop(member_name(member.name), None)
            if meta is None or not member.isfile():
                continue
            if member.size > LIMIT:
                pending.append(pool.submit(dict, id=meta[1], skip="too_large"))
            else:
                data = tar.extractfile(member).read()
                pending.append(pool.submit(convert, (data, meta)))
            drain(8 * workers)
            if not todo:
                break
        drain(0)
    if buffer:
        write_shard(out / f"part-{index:05d}.jsonl.gz", buffer)
    if todo:
        print(f"missing from archive: {len(todo)}")


def norm(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in text if c.isalnum())


def text_key(title, composer):
    words = composer.replace(".", " ").replace(",", " ").split()
    surname = norm(words[-1]) if words else ""
    name = norm(title)
    full = norm(composer)
    if full and name.endswith(full) and name != full:
        name = name[: -len(full)]
    if not name or name.startswith("untitled") or (not surname and len(name) < 8):
        return None
    return f"{surname}|{name}"


def components(keys, prints, biggest=200):
    """Union-find labels joining equal text keys and pieces sharing distinctive windows.

    Two pieces are joined by SHARED sampled windows, or by at least 3 that make up a
    large fraction of the shorter piece, so that short transposed copies are caught.
    """
    n = len(keys)
    hashes = np.concatenate([np.asarray(p, np.uint64) for p in prints] + [[]]).astype(
        np.uint64
    )
    owners = np.repeat(np.arange(n), [len(p) for p in prints])
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    _, inverse, sizes = np.unique(hashes, return_inverse=True, return_counts=True)
    keep = (sizes[inverse] > 1) & (sizes[inverse] <= COMMON)
    hashes, owners = hashes[keep], owners[keep]
    pairs = [np.empty(0, np.int64)]
    for step in range(1, COMMON):
        same = hashes[step:] == hashes[:-step]
        pairs.append(owners[:-step][same] * n + owners[step:][same])
    pairs, weight = np.unique(np.concatenate(pairs), return_counts=True)
    size = np.array([len(p) for p in prints])
    part = weight / np.maximum(np.minimum(size[pairs // n], size[pairs % n]), 1)

    by_key = {}
    for i, key in enumerate(keys):
        if key is not None:
            by_key.setdefault(key, []).append(i)
    for fraction in (0.5, 0.7, 0.9):
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(a, b):
            a, b = find(a), find(b)
            parent[max(a, b)] = min(a, b)

        for members in by_key.values():
            if len(members) <= biggest:
                for i in members[1:]:
                    join(members[0], i)
        linked = (weight >= 3) & ((part >= fraction) | (weight >= SHARED))
        for pair in pairs[linked].tolist():
            join(pair // n, pair % n)
        labels = [find(i) for i in range(n)]
        largest = max(Counter(labels).values(), default=0)
        print(f"shared-window fraction {fraction}: largest group {largest}")
        if largest <= max(biggest, n // 200):
            break
    return labels


def split_of(group):
    value = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 90 else "dev" if value < 95 else "test"


def cap(rows, total=CAP, many=16_000):
    """rows are (rank, id, part count, ...); keep a large share of 3+ part pieces."""
    rows = sorted(rows)
    large = [r for r in rows if r[2] >= 3]
    small = [r for r in rows if r[2] < 3]
    first = large[:many]
    second = small[: total - len(first)]
    return first + second + large[many : many + total - len(first) - len(second)]


def assemble(root=ROOT):
    paths = list((root / "parsed").glob("part-*.jsonl.gz"))
    rows, skips = [], Counter()
    for r in read_shards(paths):
        if "skip" in r:
            skips[r["skip"]] += 1
        else:
            key = text_key(r["title"], r["composer"])
            fp = np.array(r["_fp"], np.uint64)
            rows.append((r["_rank"], r["id"], len(r["parts"]), key, fp))
    print("skipped:", dict(skips.most_common()))
    print(f"usable: {len(rows)}, with 3+ parts: {sum(r[2] >= 3 for r in rows)}")
    rows = cap(rows)
    labels = components([r[3] for r in rows], [r[4] for r in rows])
    names = {}
    for row, label in zip(rows, labels):
        names[label] = min(names.get(label, row[1]), row[1])
    groups = {row[1]: names[label] for row, label in zip(rows, labels)}
    sizes = Counter(groups.values())
    large = sum(r[2] >= 3 for r in rows)
    print(f"selected: {len(rows)}, with 3+ parts: {large} ({large / len(rows):.1%})")
    print(f"groups: {len(sizes)}, largest: {max(sizes.values())}")

    out = root / "events"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jsonl.gz"):
        old.unlink()
    buffers = {s: [] for s in ("train", "dev", "test")}
    index = Counter()

    def flush(split):
        write_shard(out / f"{split}-{index[split]:03d}.jsonl.gz", buffers[split])
        index[split] += 1
        buffers[split].clear()

    for r in read_shards(paths):
        group = groups.get(r["id"])
        if group is None or "skip" in r:
            continue
        del r["_rank"], r["_fp"]
        r["group"] = group
        split = split_of(group)
        buffers[split].append(dumps(r))
        if len(buffers[split]) == SHARD:
            flush(split)
    for split in buffers:
        if buffers[split]:
            flush(split)


def stats(root=ROOT):
    pieces, notes, parts, programs, groups = Counter(), Counter(), Counter(), Counter(), {}
    for split in ("train", "dev", "test"):
        for r in read_shards((root / "events").glob(f"{split}-*.jsonl.gz")):
            pieces[split] += 1
            parts[len(r["parts"])] += 1
            groups.setdefault(r["group"], [0, split])[0] += 1
            assert groups[r["group"]][1] == split
            for p in r["parts"]:
                programs[p["program"]] += 1
                notes[split] += sum(map(len, p["lines"]))
    total = sum(pieces.values())
    print("pieces:", dict(pieces), total)
    print("notes:", dict(notes), sum(notes.values()))
    print("parts per piece:", sorted(parts.items()))
    print("3+ parts:", sum(v for k, v in parts.items() if k >= 3) / max(total, 1))
    print("top programs (program, parts):", programs.most_common(20))
    print("largest groups:", sorted((v[0] for v in groups.values()), reverse=True)[:5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.download:
        download(args.root)
    if args.build:
        extract(select(args.root), args.root, min(args.workers, 4))
        assemble(args.root)
    if args.stats:
        stats(args.root)
    if not (args.download or args.build or args.stats):
        parser.print_help()


if __name__ == "__main__":
    main()
