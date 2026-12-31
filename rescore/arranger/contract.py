"""Small, dependency-free contracts for score arrangement requests."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_ABILITIES = frozenset({"beginner", "intermediate", "advanced"})


@dataclass(frozen=True)
class Player:
    instrument: str
    ability: str

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, str) or not self.instrument.strip():
            raise ValueError("player instrument must be a non-empty string")
        if not isinstance(self.ability, str) or self.ability not in _ABILITIES:
            raise ValueError(
                "player ability must be beginner, intermediate, or advanced"
            )


@dataclass(frozen=True)
class Ensemble:
    players: tuple[Player, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.players, tuple):
            raise ValueError("ensemble players must be a tuple of Player records")
        if not self.players:
            raise ValueError("ensemble must contain at least one player")
        if any(not isinstance(player, Player) for player in self.players):
            raise ValueError("every ensemble entry must be a Player")

    @property
    def player_count(self) -> int:
        return len(self.players)

    @classmethod
    def from_dict(cls, data: object) -> Ensemble:
        if not isinstance(data, dict):
            raise ValueError("ensemble must be an object")
        raw_players = data.get("players")
        if not isinstance(raw_players, list) or not raw_players:
            raise ValueError("ensemble 'players' must be a non-empty list")

        players: list[Player] = []
        for index, raw in enumerate(raw_players):
            if not isinstance(raw, dict):
                raise ValueError(f"player {index + 1} must be an object")
            if "instrument" not in raw or "ability" not in raw:
                raise ValueError(f"player {index + 1} needs instrument and ability")
            try:
                players.append(
                    Player(instrument=raw["instrument"], ability=raw["ability"])
                )
            except ValueError as exc:
                raise ValueError(f"invalid player {index + 1}: {exc}") from exc

        if "player_count" in data:
            count = data["player_count"]
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("ensemble 'player_count' must be an integer")
            if count != len(players):
                raise ValueError(
                    f"ensemble 'player_count' is {count}, but players contains {len(players)} records"
                )
        return cls(tuple(players))


@dataclass(frozen=True)
class ArrangementRequest:
    full_score: Path
    ensemble: Ensemble
    simplify: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.full_score, Path):
            raise ValueError("full_score must be a pathlib.Path")
        if not isinstance(self.ensemble, Ensemble):
            raise ValueError("ensemble must be an Ensemble")
        if not isinstance(self.simplify, bool):
            raise ValueError("simplify must be a bool")

    def check(self) -> dict[str, object]:
        """Validate the source score and return a JSON-serializable summary."""
        path = self.full_score
        if not path.is_file():
            raise ValueError(f"full score file does not exist or is not a file: {path}")
        suffix = path.suffix.lower()
        if suffix not in {".musicxml", ".xml", ".json"}:
            raise ValueError(
                f"unsupported full score format for {path}. Expected MusicXML or Rescore JSON"
            )
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"full score file is not readable: {path}: {exc}") from exc
        if not content:
            raise ValueError(f"full score file is empty: {path}")

        if suffix in {".musicxml", ".xml"}:
            source_parts = self._check_musicxml(content, path)
        else:
            source_parts = self._check_rescore_json(content, path)

        return {
            "status": "validated",
            "input": str(path),
            "source_parts": source_parts,
            "player_count": self.ensemble.player_count,
            "players": [
                {"instrument": player.instrument, "ability": player.ability}
                for player in self.ensemble.players
            ],
            "simplify": self.simplify,
        }

    @staticmethod
    def _check_musicxml(content: bytes, path: Path) -> int:
        try:
            root = ET.fromstring(content)
        except ET.ParseError as exc:
            raise ValueError(f"invalid MusicXML in {path}: {exc}") from exc

        def children_named(node: ET.Element, name: str) -> list[ET.Element]:
            return [child for child in node if child.tag.rsplit("}", 1)[-1] == name]

        if root.tag.rsplit("}", 1)[-1] != "score-partwise":
            raise ValueError(f"{path} must be a MusicXML score-partwise document")
        part_lists = children_named(root, "part-list")
        parts = children_named(root, "part")
        if len(part_lists) != 1:
            raise ValueError(f"MusicXML score {path} needs one part-list")
        if not parts:
            raise ValueError(f"MusicXML score {path} has no explicit parts")
        declared = [p.get("id") for p in children_named(part_lists[0], "score-part")]
        actual = [p.get("id") for p in parts]
        if (
            not all(declared)
            or len(set(declared)) != len(declared)
            or len(set(actual)) != len(actual)
            or set(actual) != set(declared)
        ):
            raise ValueError(
                f"MusicXML part IDs in {path} must be unique and match the part-list"
            )
        for index, part in enumerate(parts, 1):
            measures = children_named(part, "measure")
            if not any(
                child.tag.rsplit("}", 1)[-1] == "note"
                for measure in measures
                for child in measure
            ):
                raise ValueError(f"MusicXML part {index} in {path} is empty")
        return len(parts)

    @staticmethod
    def _check_rescore_json(content: bytes, path: Path) -> int:
        try:
            data = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid Rescore JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Rescore JSON score {path} must be an object")
        parts = data.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError(
                f"Rescore JSON score {path} needs a non-empty 'parts' list"
            )
        for index, part in enumerate(parts, 1):
            if not isinstance(part, dict):
                raise ValueError(
                    f"Rescore JSON part {index} in {path} must be an object"
                )
            if not isinstance(part.get("name"), str) or not part["name"].strip():
                raise ValueError(
                    f"Rescore JSON part {index} in {path} needs a non-empty name"
                )
            lines = part.get("lines")
            if (
                not isinstance(lines, list)
                or not lines
                or not all(isinstance(v, list) for v in lines)
            ):
                raise ValueError(
                    f"Rescore JSON part {index} in {path} needs a list of voices"
                )
            for voice in lines:
                for event in voice:
                    if (
                        not isinstance(event, list)
                        or len(event) != 3
                        or not all(type(n) is int for n in event)
                        or event[0] < 0
                        or event[1] <= 0
                        or not 0 <= event[2] <= 127
                    ):
                        raise ValueError(
                            f"Invalid [tick, duration, MIDI pitch] in part {index} of {path}"
                        )
        return len(parts)


class ArrangementEngine(Protocol):
    def arrange(self, request: ArrangementRequest, output: Path) -> None:
        """Write the arranged target MusicXML to output."""
        ...
