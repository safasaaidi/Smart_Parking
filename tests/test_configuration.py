"""Tests M2 — configuration des places."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from smart_parking.common.models import Space
from smart_parking.configuration import (
    ConfigurationError,
    ensure_unique_space_ids,
    load_spaces_config,
    parse_spaces_config,
    save_spaces_config,
)


def _payload(**overrides):
    payload = {
        "camera_id": "camera_test",
        "image_width": 200,
        "image_height": 100,
        "spaces": [
            {
                "id": "P01",
                "polygon": [[10, 10], [50, 10], [50, 40], [10, 40]],
            },
            {
                "id": "P02",
                "polygon": [[60, 10], [100, 10], [100, 40], [60, 40]],
                "available": False,
            },
        ],
        "_note": "test",
    }
    payload.update(overrides)
    return payload


def test_parse_config_builds_spaces() -> None:
    config = parse_spaces_config(_payload())
    assert config.image_size == (200, 100)
    assert config.width == 200
    assert config.height == 100
    assert config.camera_id == "camera_test"
    assert config.note == "test"
    assert [space.space_id for space in config.spaces] == ["P01", "P02"]
    assert config.spaces[1].available is False
    assert config.space_ids == ("P01", "P02")


def test_parse_config_defaults_to_available_true() -> None:
    config = parse_spaces_config(_payload())
    assert config.spaces[0].available is True
    assert config.source_path is None


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    config = parse_spaces_config(_payload())
    target = tmp_path / "places.json"
    written = save_spaces_config(config, target)
    assert written == target
    assert target.is_file()

    reloaded = load_spaces_config(target)
    assert reloaded.space_ids == config.space_ids
    assert reloaded.image_size == config.image_size
    assert reloaded.spaces[1].available is False

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["camera_id"] == "camera_test"


def test_save_replaces_file_atomically(tmp_path: Path) -> None:
    target = tmp_path / "places.json"
    target.write_text("ancien contenu", encoding="utf-8")
    save_spaces_config(parse_spaces_config(_payload()), target)
    assert "spaces" in target.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"spaces": []},
        {"spaces": "P01"},
        {"image_width": 200, "spaces": _payload()["spaces"]},
        {"image_width": 0, "image_height": 100, "spaces": _payload()["spaces"]},
        {"spaces": [{"id": "", "polygon": [[0, 0], [1, 0], [1, 1]]}]},
        {"spaces": [{"id": "P01", "polygon": [[0, 0], [1, 0]]}]},
        {"spaces": [{"id": "P01", "polygon": [[0, 0], [300, 0], [300, 100]]}],
         "image_width": 200, "image_height": 100},
        {"spaces": [{"id": "P01", "polygon": [[0, 0], [1, 0], [1, 1]], "available": "oui"}]},
        {
            "spaces": [
                {"id": "P01", "polygon": [[0, 0], [10, 0], [10, 10]]},
                {"id": "P01", "polygon": [[20, 20], [30, 20], [30, 30]]},
            ]
        },
    ],
)
def test_parse_config_rejects_invalid_payloads(payload) -> None:
    with pytest.raises(ConfigurationError):
        parse_spaces_config(payload)


def test_load_rejects_missing_or_broken_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="introuvable"):
        load_spaces_config(tmp_path / "absent.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="illisible"):
        load_spaces_config(broken)

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="objet JSON"):
        load_spaces_config(array)


def test_ensure_unique_space_ids() -> None:
    ensure_unique_space_ids([Space("P01", [(0, 0), (10, 0), (10, 10)])])
    with pytest.raises(ConfigurationError, match="dupliqués"):
        ensure_unique_space_ids(
            [
                Space("P01", [(0, 0), (10, 0), (10, 10)]),
                Space("P01", [(20, 20), (30, 20), (30, 30)]),
            ]
        )
    with pytest.raises(ConfigurationError):
        ensure_unique_space_ids(["P01"])  # type: ignore[list-item]
