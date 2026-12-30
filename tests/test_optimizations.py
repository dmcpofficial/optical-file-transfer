"""Tests for vectorized colorspace decoding, layout rendering, and RS FEC protocol."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np

from layout import COLOR_LUT_BGR, draw_frame
from protocol import (
    bytes_to_symbols,
    decode_frame_symbols,
    prepare_frame_symbols,
    symbols_to_bytes,
)
from shared.colorspace import (
    build_calibration,
    classify_color,
    classify_colors_batch,
    decode_grid_vectorized,
)
from shared.constants import COLORS


def test_classify_all_8_colors_exact():
    rgb = np.array([COLORS[i] for i in range(8)], dtype=np.float32)
    syms, confs = classify_colors_batch(rgb)
    assert syms.tolist() == list(range(8))
    assert np.all(confs > 0.95)
    for i in range(8):
        sym, conf = classify_color(COLORS[i])
        assert sym == i and conf > 0.95


def test_bgr_calibration_and_vectorized_grid_roundtrip():
    cols, rows = 24, 10
    rng = np.random.default_rng(42)
    expected = rng.integers(0, 8, size=cols * rows, dtype=np.uint8).tolist()

    # Build a full-width 8-segment calibration bar on top + data grid below
    grid_bgr = COLOR_LUT_BGR[np.array(expected, dtype=np.uint8).reshape(rows, cols)]
    data_frame = np.repeat(np.repeat(grid_bgr, 12, axis=0), 12, axis=1)
    h_data, w = data_frame.shape[:2]

    cal_bar = np.zeros((24, w, 3), dtype=np.uint8)
    seg_w = w // 8
    for i in range(8):
        cal_bar[:, i * seg_w:(i + 1) * seg_w] = COLOR_LUT_BGR[i]

    full_frame = np.vstack([cal_bar, data_frame])
    cal = build_calibration(full_frame, (0, 0, w, full_frame.shape[0]), cols, rows)
    # Red (idx 1) in RGB must be (255, 0, 0), Blue (idx 3) must be (0, 0, 255)
    assert cal[1][0] > 200 and cal[1][2] < 50
    assert cal[3][2] > 200 and cal[3][0] < 50

    decoded = decode_grid_vectorized(data_frame, (0, 0, w, h_data), cal, cols, rows)
    assert decoded == expected


def test_layout_draw_frame_shape():
    syms = [i % 8 for i in range(100 * 60)]
    frame = draw_frame(1280, 720, 100, 60, syms)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8


def test_reed_solomon_fec_error_correction():
    payload = b"Optical air-gap transfer test payload with RS FEC!"
    symbols, enc_len = prepare_frame_symbols(
        mode=1, frame_id=1, total_frames=1, payload=payload, max_symbols=6000
    )
    raw = bytearray(symbols_to_bytes(symbols, enc_len))
    for i in range(10):
        raw[i] ^= 0xAA
    corrupted = bytes_to_symbols(bytes(raw))
    corrupted += [0] * (6000 - len(corrupted))

    info, ok = decode_frame_symbols(corrupted, enc_len)
    assert ok is True
    assert info["payload"] == payload
