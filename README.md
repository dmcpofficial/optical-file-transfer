<div align="center">

# Optical File Transfer (2D Color Matrix)

### High-Throughput Screen-to-Camera Air-Gap Data Transfer (WIP)

[![Python CI](https://img.shields.io/github/actions/workflow/status/dmcpofficial/optical-file-transfer/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=Tests)](https://github.com/dmcpofficial/optical-file-transfer/actions/workflows/ci.yml)
[![Status: WIP](https://img.shields.io/badge/Status-Work%20In%20Progress-F59E0B?style=for-the-badge)](README.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV + NumPy](https://img.shields.io/badge/OpenCV%20%2B%20NumPy-Vectorized-10B981?style=for-the-badge)](shared/colorspace.py)

<p align="center">
  <strong>8-color (3-bit/cell) optical grid encoder, Reed-Solomon FEC protocol, and real-time webcam receiver.</strong>
</p>

[Architecture](#-architecture) •
[Optimizations Applied](#-recent-optimizations--fixes) •
[Quick Start](#-quick-start) •
[Next Session Roadmap](#-next-session-roadmap-wip)

</div>

---

## 🏗️ Architecture

```mermaid
flowchart LR
    File["Input File / Text"] --> Proto["Packet + Reed-Solomon FEC<br/>(protocol.py / shared/protocol.py)"]
    Proto --> Symbols["3-Bit Color Symbols (0..7)"]
    Symbols --> Sender["Vectorized Frame Renderer<br/>(sender/main.py & layout.py)"]
    Sender -- "Screen -> Webcam" --> Detector["Grid & Color Calibration<br/>(receiver/main.py)"]
    Detector --> Decode["Vectorized HSV Classifier<br/>(shared/colorspace.py)"]
    Decode --> Out["Decoded Payload"]
```

## ⚡ Recent Optimizations & Fixes

- **Vectorized Color Classification (`shared/colorspace.py`):** Replaced the 6,000-cell per-frame Python HSV loop with a single batched NumPy HSV classifier (`classify_colors_batch` + `decode_grid_vectorized`), cutting decode overhead dramatically.
- **BGR ↔ RGB Calibration Fix (`shared/colorspace.py`, `receiver/main.py`):** Standardized calibration storage to RGB so OpenCV BGR frames no longer swap Red and Blue during grid detection and color matching.
- **Vectorized Frame Rendering (`layout.py`, `sender/main.py`):** Replaced nested per-cell `cv2.rectangle` / `pygame.draw.rect` loops with NumPy LUT indexing and nearest-neighbor scaling, reusing a single Pygame offscreen surface.
- **Bug Fixes:** Removed duplicate `Receiver` class definition, fixed `NameError` (`grabber.stop()`) on receiver exit, guarded `test_calibration_synthetic.py` with `__main__`, and removed hardcoded Desktop paths.

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated tests
pytest tests/ -v

# Run Pygame sender (calibration or message mode)
python sender/main.py --text "HELLO OPTICAL" --grid 100x60 --fps 30

# Run webcam receiver
python receiver/main.py --camera 0 --grid 100x60 --fps 30

# Run OpenCV + Reed-Solomon prototype sender
python sender.py
```

---

## 🗺️ Next Session Roadmap (WIP)

> This repository is actively in progress and saved here as a clean checkpoint for the next development session.

- [ ] Unify `protocol.py` (Reed-Solomon FEC + `OPFT`) and `shared/protocol.py` (`OFTR`) into one canonical wire protocol
- [ ] Add perspective homography warp using the 4 corner finder patterns (`layout.py` / `receiver/grid_detection.py`)
- [ ] Complete end-to-end file reassembly & SHA-256 verification on the receiver
- [ ] Add throughput / BER benchmark scripts under `benchmark/`
