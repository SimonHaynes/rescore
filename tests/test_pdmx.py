import io
import zipfile

import pytest

from benchmarks import pdmx


def note(step, octave, duration, voice=1, extra="", alter=0):
    pitch = f"<step>{step}</step><alter>{alter}</alter><octave>{octave}</octave>"
    return (
        f"<note>{extra}<pitch>{pitch}</pitch><duration>{duration}</duration>"
        f"<voice>{voice}</voice></note>"
    )


def score(*measures, attributes="", divisions=6):
    head = (
        f"<attributes><divisions>{divisions}</divisions><key><fifths>2</fifths></key>"
        "<time><beats>4</beats><beat-type>4</beat-type></time>"
        f"{attributes}</attributes>"
    )
    body = "".join(
        f"<measure>{head if i == 0 else ''}{m}</measure>"
        for i, m in enumerate(measures)
    )
    return (
        '<score-partwise><part-list><score-part id="P1"><part-name>Cl</part-name>'
        '<midi-instrument id="I1"><midi-program>72</midi-program></midi-instrument>'
        f'</score-part></part-list><part id="P1">{body}</part></score-partwise>'
    ).encode()


def lines(xml):
    return pdmx.parse(xml)["parts"][0]["lines"]


def test_transposing_instrument():
    transpose = (
        "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic>"
        "<octave-change>-1</octave-change></transpose>"
    )
    piece = pdmx.parse(score(note("D", 5, 24), attributes=transpose))
    assert piece["parts"][0]["lines"] == [[[0, 96, 60]]]
    assert piece["parts"][0]["program"] == 71
    assert piece["keys"] == [[0, 0, None]]


def test_tie_across_barline():
    xml = score(
        note("C", 4, 24, extra='<tie type="start"/>'),
        note("C", 4, 12, extra='<tie type="stop"/>') + note("D", 4, 12),
    )
    assert lines(xml) == [[[0, 144, 60], [144, 48, 62]]]


def test_triplet():
    xml = score("".join(note(s, 4, 2) for s in "CDE") + note("F", 4, 18))
    assert [n[:2] for n in lines(xml)[0]] == [[0, 8], [8, 8], [16, 8], [24, 72]]


def test_backup_two_voices_and_chord():
    xml = score(
        note("E", 5, 24)
        + "<backup><duration>24</duration></backup>"
        + note("C", 4, 12, voice=2)
        + note("G", 4, 12, voice=2, extra="<chord/>")
        + "<forward><duration>6</duration></forward>"
        + note("D", 4, 6, voice=2)
    )
    assert lines(xml) == [
        [[0, 96, 76]],
        [[0, 48, 60], [0, 48, 67], [72, 24, 62]],
    ]


def test_pickup_bar():
    piece = pdmx.parse(score(note("G", 4, 6), note("C", 5, 24)))
    assert piece["bars"] == [0, 24] and piece["length"] == 120
    assert piece["meters"] == [[0, 4, 4]]


def test_grace_and_cue_dropped():
    grace = (
        "<note><grace/><pitch><step>B</step><octave>3</octave></pitch>"
        "<voice>1</voice></note>"
    )
    xml = score(grace + note("C", 4, 12) + note("D", 4, 12, extra="<cue/>"))
    assert lines(xml) == [[[0, 48, 60]]]


def test_entities_refused_and_inconsistent_parts_skipped():
    with pytest.raises(pdmx.Skip, match="entity"):
        pdmx.parse(b'<!DOCTYPE a [<!ENTITY x "y">]><score-partwise/>')
    xml = score(note("C", 4, 24)).decode()
    second = f'<part id="P2"><measure><attributes><divisions>1</divisions></attributes>{note("C", 3, 4)}</measure><measure>{note("C", 3, 4)}</measure></part>'
    with pytest.raises(pdmx.Skip, match="measure_count"):
        pdmx.parse(xml.replace("</score-partwise>", second + "</score-partwise>").encode())


def test_mxl_container():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="a.xml"/></rootfiles></container>',
        )
        z.writestr("a.xml", score(note("C", 4, 24)))
    assert lines(pdmx.read_mxl(data.getvalue())) == [[[0, 96, 60]]]


def melody(shift, scale=1):
    pitches = [0, 4, 2, 7, 5, 9, 4, 12, 11, 7, 9, 2, 5, 4, 0, 7, 3, 8, 1, 6] * 1
    pitches += [p * 5 % 13 for p in range(40)]
    return dict(
        parts=[
            dict(lines=[[[24 * i * scale, 12, 60 + p + shift] for i, p in enumerate(pitches)]])
        ]
    )


def test_transposed_duplicate_shares_group():
    other = dict(
        parts=[dict(lines=[[[24 * i, 12, 60 + (i * i * 7) % 17] for i in range(60)]])]
    )
    prints = [pdmx.fingerprint(p) for p in (melody(0), other, melody(5, 2))]
    labels = pdmx.components(["a|one", "b|two", "c|three"], prints)
    assert labels[0] == labels[2] != labels[1]


def test_title_key_and_cap():
    assert pdmx.text_key("Ave Maria - F. Schubert", "F. Schubert") == (
        pdmx.text_key("Ave  Maria", "Franz Schubert")
    )
    rows = [(i, str(i), 1 if i < 8 else 4) for i in range(12)]
    kept = pdmx.cap(rows, total=10, many=4)
    assert len(kept) == 10 and sum(r[2] >= 3 for r in kept) == 4


def test_short_partial_copy_is_joined_but_slight_overlap_is_not():
    long = list(range(100, 200))
    prints = [long, long[:5], list(range(300, 396)) + long[50:54]]
    labels = pdmx.components([None] * 3, prints)
    assert labels[0] == labels[1] != labels[2]
