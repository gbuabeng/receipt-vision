"""Image preprocessing for receipt OCR.

Pipeline: grayscale → denoise → perspective correction → deskew → adaptive
threshold. Each stage is exposed separately so the demo UI can visualise them.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def denoise(gray: np.ndarray) -> np.ndarray:
    """Light denoising that preserves character edges."""
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7,
                                    searchWindowSize=21)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document rotation from the minimum-area rectangle around text.

    Works well for receipts because text pixels dominate and share one
    orientation. Returns degrees (positive = counter-clockwise).
    """
    # invert so text is white, then find all "ink" coordinates
    thresh = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return 0.0

    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect's angle convention varies by OpenCV version:
    # (0, 90] in some builds, [-90, 0) in others. Normalise to (-45, 45].
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    return float(angle)


def deskew(gray: np.ndarray, max_correction: float = 15.0) -> tuple[np.ndarray, float]:
    """Rotate the image to correct skew. Returns (image, applied_angle)."""
    angle = estimate_skew_angle(gray)
    if abs(angle) < 0.3 or abs(angle) > max_correction:
        return gray, 0.0

    h, w = gray.shape[:2]
    # rotate opposite to the estimated skew to straighten the text
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), -angle, 1.0)
    rotated = cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def _order_corners(corners: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = corners.sum(axis=1)
    diffs = np.diff(corners, axis=1).ravel()
    ordered[0] = corners[np.argmin(sums)]   # top-left: smallest x+y
    ordered[2] = corners[np.argmax(sums)]   # bottom-right: largest x+y
    ordered[1] = corners[np.argmin(diffs)]  # top-right: smallest y-x
    ordered[3] = corners[np.argmax(diffs)]  # bottom-left: largest y-x
    return ordered


def find_document_corners(gray: np.ndarray,
                          min_area_ratio: float = 0.25) -> np.ndarray | None:
    """Find the 4 corners of a document held against a contrasting background.

    Returns the corners ordered TL, TR, BR, BL, or None when no convincing
    quadrilateral is found (e.g. the receipt already fills the frame).
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # close small gaps in the outline so the paper edge forms one contour
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    image_area = gray.shape[0] * gray.shape[1]
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < image_area * min_area_ratio:
        return None

    perimeter = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * perimeter, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    return _order_corners(approx.reshape(4, 2).astype(np.float32))


def perspective_correct(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Warp an angled document photo to a flat, top-down view.

    Returns (image, applied). Falls back to the input untouched when no
    document quadrilateral is detected.
    """
    corners = find_document_corners(gray)
    if corners is None:
        return gray, False

    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 50 or height < 50:
        return gray, False

    target = np.array([[0, 0], [width - 1, 0],
                       [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(gray, matrix, (width, height),
                                 flags=cv2.INTER_CUBIC)
    return warped, True


def upscale(gray: np.ndarray, target_width: int = 1200,
            max_scale: float = 3.0) -> tuple[np.ndarray, float]:
    """Enlarge small images so Tesseract can resolve fine detail.

    Low-resolution photos lose decimal points and thin strokes at OCR time;
    upscaling before thresholding recovers them. Returns (image, factor).
    """
    width = gray.shape[1]
    if width >= target_width:
        return gray, 1.0
    factor = min(max_scale, target_width / width)
    resized = cv2.resize(gray, None, fx=factor, fy=factor,
                         interpolation=cv2.INTER_CUBIC)
    return resized, factor


def binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold — robust to the uneven lighting of phone photos."""
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )


def preprocess(image: np.ndarray) -> dict[str, np.ndarray | float | bool]:
    """Full pipeline. Returns intermediate stages for visualisation."""
    gray = to_grayscale(image)
    clean = denoise(gray)
    flat, perspective_applied = perspective_correct(clean)
    enlarged, scale = upscale(flat)
    straight, angle = deskew(enlarged)
    binary = binarize(straight)
    return {
        "grayscale": gray,
        "denoised": clean,
        "warped": flat,
        "deskewed": straight,
        "binary": binary,
        "skew_angle": angle,
        "perspective_applied": perspective_applied,
        "upscale_factor": scale,
    }
