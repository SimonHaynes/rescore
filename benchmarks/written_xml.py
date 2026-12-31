"""Independent checks for the MusicXML produced by :mod:`rescore.score.partscore`."""

import xml.etree.ElementTree as ET
from bisect import bisect_left
from collections import Counter, defaultdict, deque

DIV = 12
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _int(node, path, default=0):
    try:
        return int(node.findtext(path, default=str(default)))
    except (TypeError, ValueError):
        return default


def _pitch(note, transpose):
    p = note.find("pitch")
    if p is None:
        p = note.find("unpitched")
        if p is None:
            return None
        step = p.findtext("display-step")
        try:
            return (_int(p, "display-octave") + 1) * 12 + _PC[step]
        except (KeyError, TypeError):
            return None
    step = p.findtext("step")
    try:
        # MusicXML transpose is the interval added to the written pitch to
        # produce sounding pitch (including octave-change).
        return (_int(p, "octave") + 1) * 12 + _PC[step] + _int(p, "alter") + transpose
    except (KeyError, TypeError):
        return None


def _transpose(measure):
    node = measure.find("attributes/transpose")
    if node is None:
        return 0
    return _int(node, "chromatic") + 12 * _int(node, "octave-change")


def _implicit_length(measure, div):
    """Infer an implicit measure length from its first serialized voice."""
    attrs = measure.find("attributes")
    measure_div = _int(attrs, "divisions", div) if attrs is not None else div
    cursor = 0
    for child in measure:
        if child.tag == "backup":
            break
        if child.tag == "forward":
            cursor += round(_int(child, "duration") * div / measure_div)
        elif child.tag == "note" and child.find("chord") is None:
            cursor += round(_int(child, "duration") * div / measure_div)
    return cursor


def _joined_part(part, div=DIV, pickup_ticks=None):
    """Return concert-pitch (onset, duration, pitch) multiset and diagnostics."""
    notes, rests, chords, tuplet_notes = Counter(), 0, 0, 0
    issues, active = [], {}
    onset = 0
    prev_div = DIV
    transpose = 0
    tuplets = set()
    beats, beat_type = 4, 4
    measures = part.findall("measure")
    for measure_index, measure in enumerate(measures):
        attrs = measure.find("attributes")
        if attrs is not None and attrs.findtext("divisions"):
            prev_div = _int(attrs, "divisions", DIV)
        time = measure.find("attributes/time")
        if time is not None:
            beats = _int(time, "beats", beats)
            beat_type = _int(time, "beat-type", beat_type)
        nominal_capacity = (
            round(beats * div * 4 / beat_type) if beat_type else beats * div
        )
        implicit = (
            measure_index == 0
            and measure.get("number") == "0"
            and measure.get("implicit") == "yes"
        )
        if implicit:
            capacity = (
                pickup_ticks
                if pickup_ticks is not None
                else _implicit_length(measure, div)
            )
            if not 0 < capacity < nominal_capacity:
                issues.append(
                    f"{part.get('id')} measure 0: invalid implicit measure length {capacity}/{nominal_capacity} ticks"
                )
                capacity = max(0, capacity)
            grid_offset = nominal_capacity - capacity
        else:
            capacity = nominal_capacity
            grid_offset = 0
            if measure_index == 0 and pickup_ticks is not None:
                issues.append(
                    f"{part.get('id')}: expected an implicit pickup measure 0"
                )
        cursor, totals = 0, defaultdict(int)
        current_staff = current_voice = None
        base_duration = 0
        if measure.find("attributes/transpose") is not None:
            transpose = _transpose(measure)
        for child in measure:
            if child.tag == "backup":
                cursor -= round(_int(child, "duration") * div / prev_div)
                if cursor < 0:
                    issues.append(
                        f"{part.get('id')} measure {measure.get('number')}: backup before start"
                    )
                current_staff = current_voice = None
                continue
            if child.tag == "forward":
                cursor += round(_int(child, "duration") * div / prev_div)
                continue
            if child.tag != "note":
                continue
            voice = child.findtext("voice", "1")
            staff = child.findtext("staff", "1")
            dur = round(_int(child, "duration") * div / prev_div)
            chord = child.find("chord") is not None
            if not chord:
                if (
                    current_voice is not None
                    and cursor != totals[(current_staff, current_voice)]
                ):
                    issues.append(
                        f"{part.get('id')} measure {measure.get('number')}: voice timing discontinuity"
                    )
                cursor += dur
                totals[(staff, voice)] = cursor
                current_staff, current_voice = staff, voice
                base_duration = dur
            elif (staff, voice) != (current_staff, current_voice):
                issues.append(
                    f"{part.get('id')} measure {measure.get('number')}: chord crosses voice/staff"
                )
            else:
                chords += 1
                if dur != base_duration:
                    issues.append(
                        f"{part.get('id')} measure {measure.get('number')}: unequal chord durations"
                    )
            mod = child.find("time-modification")
            marks = child.findall("notations/tuplet")
            if mod is not None:
                tuplet_notes += 1
                actual, normal = _int(mod, "actual-notes"), _int(mod, "normal-notes")
                if actual != 3 or normal != 2 or mod.find("normal-type") is None:
                    issues.append(
                        f"{part.get('id')} measure {measure.get('number')}: unsupported tuplet ratio"
                    )
            tk = (staff, voice)
            for mark in marks:
                kind = mark.get("type")
                if kind == "start":
                    if tk in tuplets:
                        issues.append(
                            f"{part.get('id')} measure {measure.get('number')}: nested tuplet"
                        )
                    tuplets.add(tk)
                elif kind == "stop":
                    if tk not in tuplets:
                        issues.append(
                            f"{part.get('id')} measure {measure.get('number')}: unmatched tuplet stop"
                        )
                    tuplets.discard(tk)
            pitch = _pitch(child, transpose)
            if child.find("rest") is not None:
                rests += int(dur <= 3)
                continue
            if pitch is None:
                issues.append(
                    f"{part.get('id')} measure {measure.get('number')}: unreadable pitch"
                )
                continue
            key = (staff, voice, pitch)
            ties = {x.get("type") for x in child.findall("tie")}
            t = onset + grid_offset + cursor - dur
            if "stop" in ties:
                old = (*key, t)
                if active.get(old):
                    start, length = active[old].popleft()
                    if not active[old]:
                        del active[old]
                    t, dur = start, length + dur
                else:
                    issues.append(
                        f"{part.get('id')} measure {measure.get('number')}: unmatched tie stop"
                    )
            if "start" in ties:
                active.setdefault((staff, voice, pitch, t + dur), deque()).append(
                    (t, dur)
                )
            else:
                notes[(t, dur, pitch)] += 1
        for (staff, voice), end in totals.items():
            if end != capacity:
                issues.append(
                    f"{part.get('id')} measure {measure.get('number')}: staff {staff} voice {voice} has {end}/{capacity} ticks"
                )
        onset += nominal_capacity
    for staff, voice in tuplets:
        issues.append(
            f"{part.get('id')}: unterminated tuplet in staff {staff} voice {voice}"
        )
    if active:
        issues.append(
            f"{part.get('id')}: {sum(len(chains) for chains in active.values())} unterminated tie(s)"
        )
    return notes, rests, chords, tuplet_notes, issues


def audit(path, score=None):
    """Audit a partscore MusicXML file; optionally compare it with an assemble score.

    The returned mapping is JSON-serialisable. Pitch/onset/duration retention is
    measured after converting written pitches to concert pitch and joining ties.
    """
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    div = (
        score.get("divisions", DIV)
        if score is not None
        else _int(root, ".//divisions", DIV)
    )
    all_issues, short_rests, chords, tuplet_notes = [], 0, 0, 0
    indexed_notes = {}
    for position, part in enumerate(parts):
        result, rests, part_chords, part_tuplets, issues = _joined_part(
            part,
            div,
            pickup_ticks=(score or {}).get("pickup_ticks"),
        )
        try:
            index = int(part.get("id", "").removeprefix("P")) - 1
        except ValueError:
            index = position
        if index < 0 or index in indexed_notes:
            index = position
        indexed_notes[index] = result
        short_rests += rests
        chords += part_chords
        tuplet_notes += part_tuplets
        all_issues.extend(issues)
    printed_tempi = len(root.findall(".//direction-type/metronome"))
    playback_tempi = len(root.findall(".//sound[@tempo]"))
    expected = []
    if score is not None:
        for p in score.get("parts", []):
            expected.append(
                Counter(
                    tuple(map(int, note))
                    for line in p.get("lines", [])
                    for note in line
                )
            )
        if len(expected) != len(parts):
            all_issues.append(f"score has {len(expected)} parts; XML has {len(parts)}")
    retention = []
    if score is not None:
        for i in range(max(len(expected), max(indexed_notes, default=-1) + 1)):
            target = expected[i] if i < len(expected) else Counter()
            got = indexed_notes.get(i, Counter())
            retained = sum((target & got).values())
            wanted = sum(target.values())
            retention.append(
                {
                    "part": i + 1,
                    "present": i in indexed_notes,
                    "expected": wanted,
                    "retained": retained,
                    "missing": wanted - retained,
                    "extra": sum((got - target).values()),
                    "fraction": retained / wanted if wanted else 1.0,
                }
            )
    errors = [
        x
        for x in all_issues
        if "unmatched tie" in x or "unterminated tie" in x or "unreadable" in x
    ]
    warnings = [x for x in all_issues if x not in errors]
    return {
        "parts": len(parts),
        "divisions": div,
        "attacks": sum(sum(c.values()) for c in indexed_notes.values()),
        "short_rests": short_rests,
        "chord_tones": chords,
        "tuplet_notes": tuplet_notes,
        "printed_tempo_marks": printed_tempi,
        "playback_tempo_events": playback_tempi,
        "ties": sum(len(p.findall(".//note/tie")) for p in parts),
        "retention": retention,
        "exact_retained": sum(x["retained"] for x in retention),
        "exact_expected": sum(x["expected"] for x in retention),
        "exact_fraction": (
            sum(x["retained"] for x in retention)
            / sum(x["expected"] for x in retention)
            if sum(x["expected"] for x in retention)
            else None
        ),
        "errors": errors,
        "warnings": warnings,
    }


def _match_group(printed, sources, tolerance=0.25):
    """Map printed (quarter, duration) rows to source events one-to-one."""
    sources = sorted(
        sources,
        key=lambda event: (float(event["quarter"]), float(event["duration"])),
    )
    quarters = [float(event["quarter"]) for event in sources]
    available = [True] * len(sources)
    matched = {}

    def pair(queue, xml_index):
        while queue and not available[queue[0]]:
            queue.popleft()
        if queue:
            source_index = queue.popleft()
            available[source_index] = False
            matched[xml_index] = source_index

    exact = defaultdict(deque)
    by_onset = defaultdict(deque)

    def exact_key(onset, duration):
        return round(onset, 9), round(duration, 9)

    for source_index, event in enumerate(sources):
        onset, duration = float(event["quarter"]), float(event["duration"])
        exact[exact_key(onset, duration)].append(source_index)
        by_onset[round(onset, 9)].append(source_index)

    order = sorted(range(len(printed)), key=lambda i: (printed[i][0], printed[i][1]))
    for xml_index in order:
        onset, duration = printed[xml_index]
        pair(exact[exact_key(onset, duration)], xml_index)
    for xml_index in order:
        if xml_index not in matched:
            pair(by_onset[round(printed[xml_index][0], 9)], xml_index)

    # Successor/predecessor disjoint sets find nearest unused sources in log time.
    n = len(sources)
    next_parent = list(range(n + 1))
    prev_parent = list(range(n))

    def next_free(i):
        if i > n:
            return n
        root = i
        while next_parent[root] != root:
            root = next_parent[root]
        while next_parent[i] != i:
            parent = next_parent[i]
            next_parent[i] = root
            i = parent
        return root

    def prev_free(i):
        if i < 0:
            return -1
        root = i
        while prev_parent[root] != root:
            root = prev_parent[root]
        while prev_parent[i] != i:
            parent = prev_parent[i]
            prev_parent[i] = root
            i = parent
        return root

    def remove(i):
        next_parent[i] = next_free(i + 1)
        prev_parent[i] = prev_free(i - 1)

    for i, is_available in enumerate(available):
        if not is_available:
            remove(i)
    for xml_index in order:
        if xml_index in matched:
            continue
        onset, duration = printed[xml_index]
        insertion = bisect_left(quarters, onset)
        candidates = {prev_free(insertion - 1), next_free(insertion)} - {-1, n}
        possible = [i for i in candidates if abs(quarters[i] - onset) <= tolerance]
        if possible:
            source_index = min(
                possible,
                key=lambda i: (
                    abs(quarters[i] - onset),
                    abs(float(sources[i]["duration"]) - duration),
                    i,
                ),
            )
            available[source_index] = False
            remove(source_index)
            matched[xml_index] = source_index
    return matched, sources


def read_back(path, score, events):
    """Return printed XML attacks with source seconds where a source match exists.

    Matching is restricted to same-part, same-concert-pitch events. Exact written
    onset and duration matches win, then exact onsets, then nearby onsets within
    a quarter note. Every printed attack is returned, including unmatched extras.
    """
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    divisions = score.get("divisions", DIV)
    score_parts = score.get("parts", [])
    source_by_key = defaultdict(list)
    part_by_index = {}
    score_part_ids = {p["id"] for p in score_parts}
    for index, part in enumerate(score_parts):
        part_id = part["id"]
        part_by_index[index] = part
    for event in events:
        part_id = event.get("part")
        if part_id not in score_part_ids:
            continue
        source_by_key[(part_id, int(event["pitch"]))].append(event)

    printed_by_key = defaultdict(list)
    printed_rows = []
    for index, part_xml in enumerate(parts):
        try:
            score_index = int(part_xml.get("id", "").removeprefix("P")) - 1
        except ValueError:
            score_index = index
        score_part = part_by_index.get(score_index)
        if score_part is None:
            continue
        result, _, _, _, _ = _joined_part(
            part_xml,
            divisions,
            pickup_ticks=score.get("pickup_ticks"),
        )
        part_id = score_part["id"]
        for (onset, duration, pitch), count in result.items():
            for _ in range(count):
                row_index = len(printed_rows)
                quarter, length = onset / divisions, duration / divisions
                printed_rows.append((score_index, part_id, int(pitch), quarter, length))
                printed_by_key[(part_id, int(pitch))].append(
                    (quarter, length, row_index)
                )

    matched_sources = {}
    for key, rows in printed_by_key.items():
        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        printed = [(row[0], row[1]) for row in rows]
        matching, sources = _match_group(printed, source_by_key.get(key, []))
        for local_index, source_index in matching.items():
            matched_sources[rows[local_index][2]] = sources[source_index]

    output = []
    for row_index, (part_index, part_id, pitch, quarter, duration) in enumerate(
        printed_rows
    ):
        source = matched_sources.get(row_index)
        if source is not None:
            item = dict(source)
            item.update(part=part_id, pitch=pitch, quarter=quarter, duration=duration)
        else:
            instrument = part_by_index[part_index].get("name", "")
            item = {
                "part": part_id,
                "instrument": instrument,
                "pitch": pitch,
                "start": -1000.0 - row_index * 1e-6,
                "quarter": quarter,
                "duration": duration,
                "false_positive": True,
            }
        output.append(item)
    return output
