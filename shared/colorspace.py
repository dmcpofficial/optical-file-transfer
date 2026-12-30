"""Robust, vectorized 8-color classification using HSV distance with calibration."""

import cv2
import numpy as np
from shared.constants import COLORS, COLOR_NAMES

DEFAULT_COLORS_RGB = np.array([COLORS[i] for i in range(8)], dtype=np.float32)


def _rgb_array_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB (0-255) -> HSV ([0..360), [0..100], [0..100]) conversion."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    nz = diff > 1e-6

    r_mask = nz & (mx == r)
    g_mask = nz & (mx == g) & ~r_mask
    b_mask = nz & ~r_mask & ~g_mask

    h[r_mask] = (60.0 * ((g[r_mask] - b[r_mask]) / diff[r_mask]) + 360.0) % 360.0
    h[g_mask] = (60.0 * ((b[g_mask] - r[g_mask]) / diff[g_mask]) + 120.0) % 360.0
    h[b_mask] = (60.0 * ((r[b_mask] - g[b_mask]) / diff[b_mask]) + 240.0) % 360.0

    s = np.where(mx > 1e-6, (diff / np.where(mx > 1e-6, mx, 1.0)) * 100.0, 0.0)
    v = mx * 100.0

    return np.stack([h, s, v], axis=-1)


def _rgb_to_hsv(rgb):
    """Convert single RGB triplet [r, g, b] (0-255) to HSV."""
    return _rgb_array_to_hsv(np.asarray(rgb, dtype=np.float32))


def classify_colors_batch(rgb_batch: np.ndarray, calibration=None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized classification of N RGB pixels into 8 color indices (0-7).

    Args:
        rgb_batch: array of shape (..., 3) in RGB order (0-255).
        calibration: optional (8, 3) learned RGB reference means.

    Returns:
        (symbols, confidences) each matching rgb_batch.shape[:-1].
    """
    refs = np.asarray(calibration, dtype=np.float32) if calibration is not None else DEFAULT_COLORS_RGB
    orig_shape = rgb_batch.shape[:-1]
    flat_rgb = np.asarray(rgb_batch, dtype=np.float32).reshape(-1, 3)

    target_hsv = _rgb_array_to_hsv(flat_rgb)[:, np.newaxis, :]  # (N, 1, 3)
    ref_hsv = _rgb_array_to_hsv(refs)[np.newaxis, :, :]         # (1, 8, 3)

    h_raw = np.abs(target_hsv[..., 0] - ref_hsv[..., 0])
    h_diff = np.minimum(h_raw, 360.0 - h_raw)
    s_diff = np.abs(target_hsv[..., 1] - ref_hsv[..., 1])
    v_diff = np.abs(target_hsv[..., 2] - ref_hsv[..., 2])

    scores = h_diff + 0.5 * s_diff + 0.3 * v_diff
    scores = np.where(v_diff < 20.0, scores * 0.7, scores)

    best_idx = np.argmin(scores, axis=1)
    best_scores = scores[np.arange(scores.shape[0]), best_idx]
    confidences = np.clip(1.0 - best_scores / 180.0, 0.0, 1.0)

    return best_idx.reshape(orig_shape).astype(np.uint8), confidences.reshape(orig_shape)


def classify_color(rgb, calibration=None):
    """Classify a single RGB pixel into one of 8 colors using HSV distance."""
    syms, confs = classify_colors_batch(np.asarray(rgb, dtype=np.float32).reshape(1, 3), calibration)
    return int(syms[0]), float(confs[0])


def build_calibration(frame, grid_rect, grid_cols, grid_rows):
    """Build RGB calibration array (8, 3) from a BGR OpenCV frame's top calibration row."""
    if frame is None or grid_rect is None:
        return DEFAULT_COLORS_RGB.copy()

    gx, gy, gw, gh = grid_rect
    cal_h = max(20, gh // (grid_rows + 1))

    calibration = np.zeros((8, 3), dtype=np.float32)
    seg_w = max(1, gw // 8)

    for i in range(8):
        cx = gx + i * seg_w
        roi = frame[gy:gy + cal_h, cx:cx + seg_w]
        if roi.size > 0:
            # OpenCV frames are BGR -> store as RGB to match COLORS & classify_color
            bgr_med = np.median(roi, axis=(0, 1))
            calibration[i] = bgr_med[[2, 1, 0]]
        else:
            calibration[i] = COLORS[i]

    return calibration


def decode_grid_vectorized(frame, grid_rect, calibration, grid_cols, grid_rows) -> list[int]:
    """Fast vectorized decode of all (grid_rows x grid_cols) cells from a BGR OpenCV frame."""
    gx, gy, gw, gh = grid_rect
    roi = frame[gy:gy + gh, gx:gx + gw]
    if roi.size == 0 or grid_cols <= 0 or grid_rows <= 0:
        return [0] * (grid_cols * grid_rows)

    # Downsample grid ROI to exact (grid_cols, grid_rows) cell averages in C via INTER_AREA,
    # then convert BGR -> RGB once before batch HSV classification.
    sampled_bgr = cv2.resize(roi, (grid_cols, grid_rows), interpolation=cv2.INTER_AREA)
    sampled_rgb = cv2.cvtColor(sampled_bgr, cv2.COLOR_BGR2RGB)
    symbols, _ = classify_colors_batch(sampled_rgb, calibration)
    return symbols.reshape(-1).tolist()


def classify_cell(frame, cell_rect, calibration=None, min_confidence=0.3):
    """Classify a single cell in a BGR OpenCV frame."""
    x, y, w, h = cell_rect
    roi = frame[y:y + h, x:x + w]

    if roi.size == 0:
        return 0, 0.0

    # Use median color of cell for robustness, converting BGR -> RGB
    color_bgr = np.median(roi, axis=(0, 1))
    color_rgb = color_bgr[[2, 1, 0]]

    sym, conf = classify_color(color_rgb, calibration)
    return sym, conf
