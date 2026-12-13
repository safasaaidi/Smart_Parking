"""Tests M1 — acquisition vidéo/caméra."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from smart_parking.acquisition import AcquisitionError, VideoSource


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        pytest.skip("Codec MJPG indisponible dans cet environnement OpenCV.")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _frames(count: int = 5, width: int = 64, height: int = 48) -> list[np.ndarray]:
    result = []
    for index in range(count):
        frame = np.full((height, width, 3), 20 + 20 * index, dtype=np.uint8)
        result.append(frame)
    return result


def test_video_source_reads_frames_and_metadata(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(5))

    source = VideoSource(path)
    assert not source.is_open
    source.open()
    try:
        assert source.is_open
        info = source.info()
        assert info.width == 64
        assert info.height == 48
        assert info.frame_count == 5
        assert info.fps == pytest.approx(10.0, rel=0.1)

        read = [source.read() for _ in range(5)]
        assert all(frame is not None for frame in read)
        assert [frame.index for frame in read if frame is not None] == [0, 1, 2, 3, 4]
        assert all(
            frame.image.shape == (48, 64, 3) for frame in read if frame is not None
        )
        assert source.read() is None
    finally:
        source.release()
    assert not source.is_open


def test_video_source_frames_honours_stride_and_limit(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(10))

    with VideoSource(path) as source:
        frames = list(source.frames(max_frames=3, stride=2))

    assert [frame.index for frame in frames] == [0, 2, 4]


def test_video_source_seek_frame(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(10))

    with VideoSource(path) as source:
        source.seek_frame(5)
        frame = source.read()
        assert frame is not None
        assert frame.index == 5
        assert frame.width == 64
        assert frame.height == 48


def test_video_source_context_manager_releases(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(2))

    source = VideoSource(path)
    with source as opened:
        assert opened is source
        assert source.is_open
    assert not source.is_open


def test_video_source_missing_file_raises(tmp_path) -> None:
    with pytest.raises(AcquisitionError, match="introuvable"):
        VideoSource(tmp_path / "absent.avi")


@pytest.mark.parametrize("source", [True, -1, ""])
def test_video_source_rejects_invalid_source(source) -> None:
    with pytest.raises(AcquisitionError):
        VideoSource(source)


def test_video_source_rejects_bad_parameters(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(2))
    with pytest.raises(AcquisitionError, match="width"):
        VideoSource(path, width=0)
    with pytest.raises(AcquisitionError, match="fps"):
        VideoSource(path, fps=0)
    with VideoSource(path) as source:
        with pytest.raises(AcquisitionError, match="stride"):
            list(source.frames(stride=0))
        with pytest.raises(AcquisitionError, match="max_frames"):
            list(source.frames(max_frames=-2))
        with pytest.raises(AcquisitionError, match="index"):
            source.seek_frame(-1)


def test_video_source_read_before_open_raises(tmp_path) -> None:
    path = tmp_path / "clip.avi"
    _write_video(path, _frames(2))
    source = VideoSource(path)
    with pytest.raises(AcquisitionError, match="ouverte"):
        source.read()
