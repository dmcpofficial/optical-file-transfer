<div align="center">

<img src="docs/images/banner.svg" alt="Optical File Transfer Banner" width="100%" />

<br/><br/>

[![CI](https://github.com/dmcpofficial/optical-file-transfer/actions/workflows/ci.yml/badge.svg)](https://github.com/dmcpofficial/optical-file-transfer/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/Status-v0.1.0_WIP-F59E0B?style=flat-square)
[![Author](https://img.shields.io/badge/Created_by-Pasindu_Dissanayaka_(@dmcpofficial)-18181B?style=flat-square&logo=github&logoColor=white)](https://github.com/dmcpofficial)
![License](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-NumPy_Vectorized-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![FEC](https://img.shields.io/badge/FEC-Reed--Solomon_GF(256)-06B6D4?style=flat-square)

<p>
  <strong>High-throughput screen-to-camera air-gapped optical data transfer</strong> encoding 3 bits per cell across an 8-color 2D matrix with <strong>Reed-Solomon FEC</strong>, vectorized NumPy HSV classification, and real-time webcam decoding.
</p>

<p>
  <a href="#system-architecture">Architecture</a> &bull;
  <a href="#recent-optimizations--fixes">Optimizations</a> &bull;
  <a href="#quick-start-installation">Quick Start</a> &bull;
  <a href="#next-session-roadmap-wip">Roadmap</a> &bull;
  <a href="CHANGELOG.md">Changelog</a> &bull;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

</div>

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Recent Optimizations & Fixes](#recent-optimizations--fixes)
3. [Quick Start Installation](#quick-start-installation)
4. [Project Structure](#project-structure)
5. [Next Session Roadmap (WIP)](#next-session-roadmap-wip)
6. [About Me & Credits](#about-me--credits)

---

## System Architecture

```mermaid
flowchart LR
    File["Input File / Text"] --> Proto["Packet + Reed-Solomon FEC<br/>(protocol.py / shared/protocol.py)"]
    Proto --> Symbols["3-Bit Color Symbols (0..7)"]
    Symbols --> Sender["Vectorized Frame Renderer<br/>(sender/main.py &amp; layout.py)"]
    Sender -- "Screen -> Webcam" --> Detector["Grid &amp; Color Calibration<br/>(receiver/main.py)"]
    Detector --> Decode["Vectorized HSV Classifier<br/>(shared/colorspace.py)"]
    Decode --> Out["Decoded Payload"]
```

---

## Recent Optimizations & Fixes

| Area | Improvement | Impact |
| :--- | :--- | :--- |
| **Color Decoding (`shared/colorspace.py`)** | Replaced 6,000-cell per-frame Python HSV loop with batched NumPy (`classify_colors_batch` + `decode_grid_vectorized`) | **~29.3 ms / 6,000 cells** (capable of 30+ FPS CPU decode) |
| **Frame Rendering (`layout.py`, `sender/main.py`)** | Replaced nested per-cell `cv2.rectangle` & `pygame.draw.rect` loops with NumPy LUT + fast scaling & reused offscreen surface | **~4.7 ms** per 100×60 720p frame |
| **BGR ↔ RGB Calibration (`shared/colorspace.py`, `receiver/main.py`)** | Standardized calibration means to RGB when reading OpenCV BGR frames | Eliminated Red/Blue channel inversion during classification |
| **Receiver Stability (`receiver/main.py`)** | Removed duplicate `Receiver` class and fixed uninitialized `grabber.stop()` exit `NameError` | Clean receiver startup & exit |
| **Test Hygiene (`test_calibration_synthetic.py`, `tests/`)** | Guarded synthetic calibration with `__main__` and added `tests/test_optimizations.py` | **9/9 pytest passing** in ~0.2s + GitHub Actions CI |

---

## Quick Start Installation

```bash
# 1. Clone & install dependencies
git clone https://github.com/dmcpofficial/optical-file-transfer.git
cd optical-file-transfer
pip install -r requirements.txt

# 2. Run automated tests
pytest tests/ -v

# 3. Run Pygame sender (message or calibration mode)
python sender/main.py --text "HELLO OPTICAL" --grid 100x60 --fps 30

# 4. Run webcam receiver
python receiver/main.py --camera 0 --grid 100x60 --fps 30

# 5. Run OpenCV + Reed-Solomon prototype sender
python sender.py
```

---

## Project Structure

```text
optical-file-transfer/
├── protocol.py                    # Reed-Solomon GF(256) FEC + OPFT packet framing
├── layout.py                      # Vectorized 2D color grid & QR-style finder patterns
├── sender.py                      # OpenCV + RS-FEC multi-mode sender prototype
├── sender/main.py                 # Pygame high-FPS sender & sequential calibration
├── receiver/
│   ├── main.py                    # Webcam receiver, grid detector & color calibration
│   ├── capture.py                 # Camera capture helper
│   └── grid_detection.py          # Contour-based grid detection helper
├── shared/
│   ├── constants.py               # 8-color palette & protocol constants
│   ├── colorspace.py              # Vectorized NumPy HSV batch classifier
│   └── protocol.py                # Binary OFTR packet encoder/decoder
├── tests/
│   ├── test_protocol.py           # Packet & symbol roundtrip tests
│   └── test_optimizations.py      # Vectorized decode, BGR/RGB calibration & RS-FEC tests
└── .github/workflows/ci.yml       # Python 3.11–3.12 pytest CI
```

---

## Next Session Roadmap (WIP)

> Saved as a clean, tested WIP checkpoint to continue in the next session.

- [ ] Unify `protocol.py` (Reed-Solomon FEC + `OPFT`) and `shared/protocol.py` (`OFTR`) into one canonical wire protocol
- [ ] Add 4-point perspective homography warp using the corner finder patterns (`layout.py` / `receiver/grid_detection.py`)
- [ ] Complete end-to-end file reassembly & SHA-256 verification on the receiver
- [ ] Add live throughput & Bit Error Rate (BER) benchmarks under `benchmark/`

---

## About Me & Credits

> **Pasindu Dissanayaka** ([`@dmcpofficial`](https://github.com/dmcpofficial)) — Creator & Lead Developer of **Optical File Transfer**.

| Role | Creator | Profile |
| :--- | :--- | :--- |
| **Creator & Developer** | **Pasindu Dissanayaka** | [![GitHub](https://img.shields.io/badge/GitHub-@dmcpofficial-18181B?style=flat-square&logo=github&logoColor=white)](https://github.com/dmcpofficial) |

---

## License

Released under the [MIT License](LICENSE) &copy; 2026 **Pasindu Dissanayaka (`@dmcpofficial`)**. See [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

<div align="center">
Designed &amp; built with care by <a href="https://github.com/dmcpofficial"><strong>Pasindu Dissanayaka (@dmcpofficial)</strong></a> &bull; High-speed air-gapped optical data transfer.
</div>
