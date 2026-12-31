"""Range-download a small, reproducible BSD subset (no full ZIP download)."""

import argparse
import binascii
import struct
import urllib.request
import zlib
from pathlib import Path

URL = "https://zenodo.org/api/records/20344500/files/BSD.zip/content"


def central(url=URL):
    # BSD is ZIP64; the EOCD and central directory are only ~0.6 MB at the tail.
    total = 34321400583
    tail = 500000
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={total - tail}-{total - 1}"}
    )
    b = get_range(req, tail)
    i = b.rfind(b"PK\x06\x06")
    size, off = struct.unpack_from("<QQ", b, i + 40)[-2:]
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={off}-{off + size - 1}"}
    )
    return get_range(req, size)


def entries(b):
    i = 0
    while (i := b.find(b"PK\x01\x02", i)) >= 0:
        f = struct.unpack_from("<4s6H3I5H2I", b, i)
        n, x, c = f[10:13]
        name = b[i + 46 : i + 46 + n].decode()
        extra = b[i + 46 + n : i + 46 + n + x]
        off = f[16]
        if off == 0xFFFFFFFF:
            j = 0
            while j + 4 <= len(extra):
                tag, ln = struct.unpack_from("<HH", extra, j)
                v = extra[j + 4 : j + 4 + ln]
                j += 4 + ln
                if tag == 1:
                    q = 0
                    if f[9] == 0xFFFFFFFF:
                        q += 8
                    if f[8] == 0xFFFFFFFF:
                        q += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack_from("<Q", v, q)[0]
                    break
        yield name, f[8], f[9], f[7], off
        i += 46 + n + x + c


SOURCES = [
    "021-01_Scherchen1955",
    "021-02_Schuricht1952",
    "021-03_Walter1959",
    "021-04_Walter1959",
    "055-01_Walter1949",
    "055-02_Koussevitzky1947",
    "055-03_Boult1962",
    "055-04_Ansermet1958",
    "067-01_Walter1963",
    "067-02_Walter1963",
    "067-03_Walter1961",
    "067-04_Ormandy1956",
    "055-01_Munch1958",
]
ROOT = Path.home() / ".cache/rescore/bsd"


def get_range(req, n):
    with urllib.request.urlopen(req, timeout=100) as response:
        if response.status != 206:
            raise ValueError("Server did not honour partial request")
        data = response.read(n + 1)
        if len(data) != n:
            raise ValueError("Invalid HTTP range length")
        return data


def fetch(url, out, comp, uncomp, crc, off):
    if out.exists() and out.stat().st_size == uncomp:
        return
    # Fetch one header and compressed stream in one request. Allow room for
    # the member name and ZIP64 extra field. Read the stream incrementally.
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={off}-{off + comp + 1023}"}
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as response, temp.open("wb") as f:
        if response.status != 206:
            raise ValueError("Need an HTTP range response")
        h = response.read(30)
        if h[:4] != b"PK\x03\x04" or struct.unpack_from("<H", h, 8)[0] != 8:
            raise ValueError("Expected a deflated BSD member")
        n, x = struct.unpack_from("<HH", h, 26)
        if n + x > 994:
            raise ValueError("Unexpectedly long header")
        response.read(n + x)
        check = 0
        inflater = zlib.decompressobj(-15)
        left = comp
        while left:
            block = response.read(min(left, 512 * 1024))
            if not block:
                raise EOFError("Incomplete BSD member")
            left -= len(block)
            raw = inflater.decompress(block)
            check = binascii.crc32(raw, check)
            f.write(raw)
        if not inflater.eof or f.tell() != uncomp or check != crc:
            raise ValueError("BSD member did not pass size and CRC checks")
    temp.replace(out)


def main():
    import time

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    root = ap.parse_args().root
    members = {n: info for n, *info in entries(central())}
    for item in SOURCES:
        stem = "Beethoven_Op" + item
        for sub, suffix in [
            ("03_NoteAnnotations/Note-Level-Alignment", ".csv"),
            ("02_Audio/wav_44100", ".wav"),
        ]:
            name = sub + "/" + stem + suffix
            info = members["BSD_1.0/" + name]
            for retry in range(3):
                try:
                    fetch(URL, root / name, *info)
                    print(name, flush=True)
                    break
                except (OSError, ValueError, EOFError) as exc:
                    print("Attempt", retry + 1, name, exc, flush=True)
                    time.sleep(5 * (retry + 1))
            else:
                print("Missing", name, flush=True)


if __name__ == "__main__":
    main()
