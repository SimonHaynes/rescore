"""Validate MusicXML files against the locally cached MusicXML 4.0 XSD."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lxml import etree

SCHEMA = Path.home() / ".cache/rescore/musicxml-4/musicxml.xsd"
XSD_BASE = "http://www.musicxml.org/xsd/"


def load_schema(path=SCHEMA):
    """Compile the cached schema with imports resolved only from its folder."""
    path = Path(path).expanduser().resolve()
    folder = path.parent
    raw = path.read_bytes().replace(XSD_BASE.encode(), (folder.as_uri() + "/").encode())
    parser = etree.XMLParser(no_network=True, resolve_entities=False)
    root = etree.fromstring(raw, parser, base_url=path.as_uri())
    return etree.XMLSchema(root)


def xml_files(paths):
    found = set()
    missing = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_dir():
            found.update(p.resolve() for p in path.rglob("*.musicxml") if p.is_file())
        elif path.is_file():
            found.add(path.resolve())
        else:
            missing.append(path)
    return sorted(found), missing


def validate(paths, schema_path=SCHEMA):
    schema = load_schema(schema_path)
    files, missing = xml_files(paths)
    failures = [(path, "input path does not exist") for path in missing]
    if not files and not failures:
        failures.append((Path(paths[0]), "no MusicXML files found"))
    for path in files:
        try:
            document = etree.parse(str(path), etree.XMLParser(no_network=True))
            schema.assertValid(document)
        except (OSError, etree.XMLSyntaxError, etree.DocumentInvalid) as exc:
            message = str(exc).splitlines()[0]
            failures.append((path, message))
    return files, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="MusicXML files or directories"
    )
    parser.add_argument(
        "--schema", type=Path, default=SCHEMA, help="cached MusicXML 4.0 XSD"
    )
    args = parser.parse_args(argv)
    try:
        files, failures = validate(args.paths, args.schema)
    except (OSError, etree.XMLSyntaxError, etree.XMLSchemaParseError) as exc:
        print(f"schema error: {str(exc).splitlines()[0]}", file=sys.stderr)
        return 2
    for path, message in failures:
        print(f"FAIL {path}: {message}")
    print(
        f"MusicXML XSD: {len(files) - len([p for p, _ in failures if p in files])} pass, {len(failures)} fail"
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
