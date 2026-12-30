# Changelog

All notable changes to **Optical File Transfer** are documented here.

## [0.1.0-wip] - 2026-12-30
### Added
- Vectorized NumPy HSV batch classification (`classify_colors_batch`, `decode_grid_vectorized`) in `shared/colorspace.py`.
- Unit tests for vectorized decoding, BGR/RGB calibration, layout rendering, and Reed-Solomon FEC (`tests/test_optimizations.py`).
- GitHub Actions Python 3.11–3.12 CI workflow, custom SVG banner, and WIP roadmap documentation.

### Fixed
- BGR↔RGB channel inversion in `build_calibration`, `GridDetector.detect_grid`, and `_calibrate_colors*`.
- Duplicate `Receiver` class definition and uninitialized `grabber.stop()` `NameError` in `receiver/main.py`.
- Unguarded top-level execution in `test_calibration_synthetic.py` and hardcoded Desktop path in `layout.py`.
