"""Tests M8 — mouvement (MOG2), composantes et comptage de flux."""

from __future__ import annotations

import numpy as np
import pytest

from smart_parking.motion import (
    MotionComponent,
    MotionConfig,
    MotionCounter,
    MotionCounterConfig,
    MotionDetector,
    MotionError,
)


def _component(x: float, y: float, *, area: int = 100) -> MotionComponent:
    return MotionComponent(
        x=int(x) - 5,
        y=int(y) - 5,
        width=10,
        height=10,
        area=area,
        centroid_x=float(x),
        centroid_y=float(y),
    )


def test_detects_a_moving_rectangle() -> None:
    detector = MotionDetector(
        MotionConfig(
            history=50,
            var_threshold=8.0,
            min_area=30,
            warmup_frames=5,
            morph_kernel_size=3,
        )
    )

    blank = np.zeros((120, 160), dtype=np.uint8)
    warmed = [detector.detect(blank) for _ in range(5)]
    assert all(not result.components for result in warmed)

    frames = []
    for offset in range(12):
        frame = blank.copy()
        x = 10 + offset * 6
        frame[40:80, x : x + 25] = 255
        frames.append(detector.detect(frame))

    assert any(result.components for result in frames)
    detected = next(result for result in frames if result.components)
    assert detected.motion_area > 0
    assert 0.0 < detected.motion_ratio <= 1.0
    assert detected.is_motion
    assert detected.foreground_mask.shape == blank.shape

    drawn = detected.draw(np.zeros((120, 160, 3), dtype=np.uint8))
    assert drawn.shape == (120, 160, 3)
    assert np.count_nonzero(drawn) > 0


def test_detector_reset_clears_state() -> None:
    detector = MotionDetector(MotionConfig(history=10, min_area=5, warmup_frames=0))
    frame = np.zeros((40, 40), dtype=np.uint8)
    first = detector.detect(frame)
    assert first.frame_index == 0
    detector.reset()
    second = detector.detect(frame)
    assert second.frame_index == 0
    assert detector.background is not None


def test_detector_validates_frame() -> None:
    detector = MotionDetector()
    with pytest.raises(MotionError, match="uint8"):
        detector.detect(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(MotionError, match="2D"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(MotionError, match="numpy.ndarray"):
        detector.detect([[1, 2]])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"history": 0},
        {"var_threshold": 0},
        {"min_area": 0},
        {"max_area": 10, "min_area": 20},
        {"morph_kernel_size": 2},
        {"morph_iterations": -1},
        {"warmup_frames": -1},
        {"connectivity": 6},
        {"learning_rate": 2},
    ],
)
def test_motion_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(MotionError):
        MotionConfig(**kwargs)


def test_counter_detects_forward_and_backward_crossings() -> None:
    counter = MotionCounter(
        MotionCounterConfig(
            line_start=(50.0, 0.0),
            line_end=(50.0, 100.0),
            max_match_distance=40.0,
            min_displacement=1.0,
        )
    )

    # x=60 est du côté négatif, x=40 du côté positif.
    assert counter.update([_component(60, 50)], frame_index=0) == ()
    forward = counter.update([_component(40, 50)], frame_index=1)
    assert len(forward) == 1
    assert forward[0].direction == "forward"
    assert forward[0].from_side == -1
    assert forward[0].to_side == 1
    assert counter.forward_count == 1

    backward = counter.update([_component(60, 50)], frame_index=2)
    assert len(backward) == 1
    assert backward[0].direction == "backward"
    assert counter.backward_count == 1


def test_counter_ignores_parallel_motion() -> None:
    counter = MotionCounter(
        MotionCounterConfig(
            line_start=(50.0, 0.0),
            line_end=(50.0, 100.0),
            max_match_distance=40.0,
        )
    )
    counter.update([_component(20, 10)])
    assert counter.update([_component(20, 80)]) == ()
    assert counter.forward_count == 0
    assert counter.backward_count == 0


def test_counter_expires_missing_tracks() -> None:
    counter = MotionCounter(
        MotionCounterConfig(
            line_start=(0.0, 50.0),
            line_end=(100.0, 50.0),
            max_missing_updates=1,
        )
    )
    counter.update([_component(20, 20)])
    assert counter.active_tracks == 1
    counter.update([])
    assert counter.active_tracks == 1
    counter.update([])
    assert counter.active_tracks == 0
    counter.reset()
    assert counter.active_tracks == 0
    assert counter.forward_count == 0


def test_counter_validates_inputs() -> None:
    with pytest.raises(MotionError):
        MotionCounterConfig(line_start=(0, 0), line_end=(0, 0))
    with pytest.raises(MotionError):
        MotionCounterConfig(line_start=(0, 0), line_end=(1, 1), max_match_distance=0)
    counter = MotionCounter(MotionCounterConfig(line_start=(0, 0), line_end=(1, 1)))
    with pytest.raises(MotionError, match="MotionComponent"):
        counter.update(["nope"])  # type: ignore[list-item]
