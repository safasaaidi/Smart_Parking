"""Tests de l'adaptateur M1/M2/M3 -> dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smart_parking.detection import DetectorConfig, detect_all_spaces
from smart_parking.pipeline import PipelineError, VideoSnapshotProvider
from smart_parking.preprocessing import PreprocessConfig


def _config(path: Path, *, width: int = 160, height: int = 120) -> Path:
    payload = {
        "camera_id": "camera_test",
        "image_width": width,
        "image_height": height,
        "spaces": [
            {
                "id": "P01",
                "polygon": [[40, 30], [120, 30], [120, 90], [40, 90]],
            }
        ],
        "_note": "configuration de test synthétique",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_video(path: Path, *, occupied: bool = True) -> None:
    width, height = 160, 120
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (width, height),
    )
    if not writer.isOpened():
        pytest.skip("Codec MJPG indisponible dans cet environnement OpenCV.")
    try:
        for index in range(6):
            frame = np.full((height, width, 3), 120, dtype=np.uint8)
            if occupied and index >= 2:
                frame[35:85, 45:115] = 235
            writer.write(frame)
    finally:
        writer.release()


def _preprocess() -> PreprocessConfig:
    return PreprocessConfig(use_clahe=False, use_blur=True, blur_kernel_size=3)


def test_provider_builds_snapshot_from_video_reference(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, occupied=True)
    config = _config(tmp_path / "places.json")

    provider = VideoSnapshotProvider(
        video,
        config,
        reference_frame_index=0,
        frame_index=5,
        preprocess_config=_preprocess(),
    )
    snapshot = provider.load_snapshot()

    assert snapshot.frame_gray.ndim == 2
    assert snapshot.frame_gray.shape == snapshot.reference_gray.shape == (120, 160)
    assert snapshot.frame_gray.dtype == np.uint8
    assert snapshot.is_demo is False
    assert snapshot.polygon_reference_size == (160, 120)
    assert len(snapshot.spaces) == 1
    assert snapshot.spaces[0].space_id == "P01"
    assert snapshot.metadata["frame_index"] == 5
    assert snapshot.metadata["reference_frame_index"] == 0
    assert "preprocess" in snapshot.metadata
    assert "M1/M3" in snapshot.source_label

    results = detect_all_spaces(
        snapshot.frame_gray,
        snapshot.reference_gray,
        snapshot.spaces,
        DetectorConfig(),
        polygon_reference_size=snapshot.polygon_reference_size,
        continue_on_error=True,
    )
    assert results[0].status == "occupied"


def test_provider_accepts_reference_image(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, occupied=True)
    config = _config(tmp_path / "places.json")

    reference = tmp_path / "reference.png"
    assert cv2.imwrite(str(reference), np.full((120, 160, 3), 120, dtype=np.uint8))

    provider = VideoSnapshotProvider(
        video,
        config,
        reference_path=reference,
        frame_index=5,
        preprocess_config=_preprocess(),
    )
    snapshot = provider.load_snapshot()
    assert snapshot.reference_gray.shape == (120, 160)
    assert snapshot.metadata["reference"] == str(reference)


def test_provider_validates_reference_configuration(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video)
    config = _config(tmp_path / "places.json")

    with pytest.raises(PipelineError, match="OU"):
        VideoSnapshotProvider(
            video,
            config,
            reference_path=tmp_path / "ref.png",
            reference_frame_index=0,
        )
    with pytest.raises(PipelineError, match="référence"):
        VideoSnapshotProvider(video, config)
    with pytest.raises(PipelineError, match="introuvable"):
        VideoSnapshotProvider(
            video,
            config,
            reference_path=tmp_path / "absent.png",
        )
    with pytest.raises(PipelineError, match="M2 introuvable"):
        VideoSnapshotProvider(
            video,
            tmp_path / "absent.json",
            reference_frame_index=0,
        )


def test_provider_rejects_dimension_mismatch(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video)
    config = _config(tmp_path / "places.json")
    reference = tmp_path / "reference.png"
    assert cv2.imwrite(str(reference), np.full((80, 100, 3), 120, dtype=np.uint8))

    provider = VideoSnapshotProvider(
        video,
        config,
        reference_path=reference,
        frame_index=3,
    )
    with pytest.raises(PipelineError, match="dimensions"):
        provider.load_snapshot()


def test_provider_rejects_frame_out_of_range(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video)
    config = _config(tmp_path / "places.json")
    provider = VideoSnapshotProvider(
        video,
        config,
        reference_frame_index=0,
        frame_index=999,
    )
    with pytest.raises(PipelineError, match="frame"):
        provider.load_snapshot()


def test_provider_rejects_missing_video(tmp_path: Path) -> None:
    config = _config(tmp_path / "places.json")
    provider = VideoSnapshotProvider(
        tmp_path / "absent.avi",
        config,
        reference_frame_index=0,
    )
    with pytest.raises(PipelineError, match="M1"):
        provider.load_snapshot()
