"""Unit tests for perspective correction (4-point document detection)."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocess import find_document_corners, perspective_correct, preprocess


def _document_on_background(offset: int = 40) -> np.ndarray:
    """A bright tilted quadrilateral 'page' on a dark background."""
    img = np.full((400, 300), 40, dtype=np.uint8)
    corners = np.array([
        [60, 50 + offset // 2],       # top-left, nudged to break symmetry
        [250, 40],                    # top-right
        [260, 360],                   # bottom-right
        [50, 350],                    # bottom-left
    ], dtype=np.int32)
    cv2.fillPoly(img, [corners], color=230)
    return img


def test_find_document_corners_on_clear_quad():
    corners = find_document_corners(_document_on_background())
    assert corners is not None
    assert corners.shape == (4, 2)
    # TL must be left of TR and above BL
    tl, tr, _, bl = corners
    assert tl[0] < tr[0]
    assert tl[1] < bl[1]


def test_find_document_corners_none_when_page_fills_frame():
    # a receipt photographed edge-to-edge has no outline to detect
    full_frame = np.full((400, 300), 240, dtype=np.uint8)
    assert find_document_corners(full_frame) is None


def test_find_document_corners_none_for_small_shape():
    img = np.full((400, 300), 40, dtype=np.uint8)
    cv2.rectangle(img, (140, 190), (170, 220), color=230, thickness=-1)
    assert find_document_corners(img) is None


def test_perspective_correct_warps_detected_document():
    warped, applied = perspective_correct(_document_on_background())
    assert applied is True
    # the warp should crop to the page: the result is mostly bright paper
    assert float(np.mean(warped > 128)) > 0.9


def test_perspective_correct_passthrough_without_document():
    original = np.full((200, 200), 240, dtype=np.uint8)
    out, applied = perspective_correct(original)
    assert applied is False
    assert np.array_equal(out, original)


def test_preprocess_exposes_perspective_stage():
    color = cv2.cvtColor(_document_on_background(), cv2.COLOR_GRAY2BGR)
    stages = preprocess(color)
    assert "warped" in stages
    assert isinstance(stages["perspective_applied"], bool)
