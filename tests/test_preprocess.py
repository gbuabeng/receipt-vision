"""Unit tests for the OpenCV preprocessing stages (src/preprocess.py).

Images are synthesised with numpy/OpenCV, so no Tesseract install is needed.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.preprocess import (
    binarize,
    deskew,
    estimate_skew_angle,
    preprocess,
    to_grayscale,
    upscale,
)


def _text_image(angle: float = 0.0) -> np.ndarray:
    """A light page with several dark text-like lines, optionally rotated."""
    img = np.full((400, 300), 240, dtype=np.uint8)
    for y in range(60, 340, 40):
        cv2.putText(img, "LOREM IPSUM 12.34", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 30, 2)
    if angle:
        matrix = cv2.getRotationMatrix2D((150, 200), angle, 1.0)
        img = cv2.warpAffine(img, matrix, (300, 400),
                             borderMode=cv2.BORDER_REPLICATE)
    return img


def test_to_grayscale_from_bgr():
    color = np.zeros((10, 10, 3), dtype=np.uint8)
    gray = to_grayscale(color)
    assert gray.ndim == 2 and gray.shape == (10, 10)


def test_to_grayscale_passthrough_copies():
    gray = np.zeros((10, 10), dtype=np.uint8)
    out = to_grayscale(gray)
    assert out.ndim == 2
    out[0, 0] = 255
    assert gray[0, 0] == 0  # input must not be mutated


def test_estimate_skew_angle_near_zero_for_straight_text():
    assert abs(estimate_skew_angle(_text_image(0.0))) < 1.0


@pytest.mark.parametrize("angle", [-6.0, 4.0])
def test_estimate_skew_angle_detects_rotation(angle):
    estimated = estimate_skew_angle(_text_image(angle))
    assert estimated == pytest.approx(angle, abs=1.5)


def test_estimate_skew_angle_blank_image_is_zero():
    blank = np.full((100, 100), 255, dtype=np.uint8)
    assert estimate_skew_angle(blank) == 0.0


def test_deskew_corrects_rotated_text():
    rotated = _text_image(5.0)
    straightened, applied = deskew(rotated)
    assert applied != 0.0
    assert abs(estimate_skew_angle(straightened)) < 1.0


def test_deskew_skips_tiny_and_extreme_angles():
    straight = _text_image(0.0)
    _, applied = deskew(straight)
    assert applied == 0.0

    heavily_rotated = _text_image(30.0)
    out, applied = deskew(heavily_rotated, max_correction=15.0)
    assert applied == 0.0
    assert out is heavily_rotated or np.array_equal(out, heavily_rotated)


def test_upscale_enlarges_small_images():
    small = np.zeros((200, 400), dtype=np.uint8)
    out, factor = upscale(small, target_width=1200, max_scale=3.0)
    assert factor == 3.0
    assert out.shape == (600, 1200)


def test_upscale_leaves_large_images_alone():
    large = np.zeros((900, 1600), dtype=np.uint8)
    out, factor = upscale(large, target_width=1200)
    assert factor == 1.0
    assert out is large


def test_binarize_is_binary():
    binary = binarize(_text_image())
    assert set(np.unique(binary)).issubset({0, 255})


def test_preprocess_returns_all_stages():
    color = cv2.cvtColor(_text_image(2.0), cv2.COLOR_GRAY2BGR)
    stages = preprocess(color)
    for key in ("grayscale", "denoised", "deskewed", "binary"):
        assert key in stages and stages[key].ndim == 2
    assert isinstance(stages["skew_angle"], float)
