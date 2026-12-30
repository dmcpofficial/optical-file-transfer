"""Receiver: captures webcam, detects grid, classifies colors, decodes symbols."""

import sys
import os
import time
import threading
import queue
import collections
import argparse

# Ensure shared package is importable from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import cv2

from shared.constants import (
    COLORS, COLOR_NAMES, MODE_BUDGET, MODE_MID, MODE_HIGH, MODE_ULTRA,
    DEFAULT_GRID_COLS, DEFAULT_GRID_ROWS, FPS_OPTIONS, MIN_CELL_SIZE,
)
from shared.protocol import parse_packet, decode_symbols, symbols_to_text
from shared.colorspace import build_calibration, classify_cell, decode_grid_vectorized


class FrameStats:
    def __init__(self):
        self.frames_received = 0
        self.frames_lost = 0
        self.bits_received = 0
        self.symbol_errors = 0
        self.crc_ok = 0
        self.crc_fail = 0
        self.start_time = None

    def start(self):
        self.start_time = time.perf_counter()

    def elapsed(self):
        if self.start_time is None:
            return 0
        return time.perf_counter() - self.start_time

    def report(self):
        elapsed = self.elapsed()
        if elapsed == 0:
            return {}
        return {
            'elapsed_s': elapsed,
            'frames_received': self.frames_received,
            'frames_lost': self.frames_lost,
            'detected_fps': self.frames_received / elapsed,
            'bits_received': self.bits_received,
            'kb_received': self.bits_received / 1024 / 8,
            'raw_kbps': self.bits_received / elapsed / 1024 / 8,
            'symbol_errors': self.symbol_errors,
            'crc_ok': self.crc_ok,
            'crc_fail': self.crc_fail,
            'per': self.crc_fail / max(1, self.crc_ok + self.crc_fail),
        }


class GridDetector:
    """Detect the 8-color calibration row and grid boundaries."""
    
    def __init__(self, expected_cols=100, expected_rows=60):
        self.expected_cols = expected_cols
        self.expected_rows = expected_rows
        self.calibration = None
    
    def detect_grid(self, frame):
        """Detect grid region in frame.
        
        Strategy: look for a row with 8 distinct colors across the top portion.
        Returns (grid_rect, calibration) or (None, None).
        """
        h, w = frame.shape[:2]
        # Search top third of frame for calibration row (convert BGR -> RGB once)
        search_h = max(12, h // 3)
        top_rgb = cv2.cvtColor(frame[:search_h], cv2.COLOR_BGR2RGB)
        best_score = -1
        best_y = 0
        step_x = max(1, w // 16)

        for y in range(0, search_h - 10, 3):
            row_colors = []
            for x in range(0, w - 10, step_x):
                roi = top_rgb[y:y+10, x:x+10]
                if roi.size == 0:
                    continue
                med = np.median(roi, axis=(0, 1))
                row_colors.append((int(med[0]), int(med[1]), int(med[2])))
            score = self._score_row(row_colors)
            if score > best_score:
                best_score = score
                best_y = y
        
        if best_score < 5:  # Need at least 5 of 8 colors
            return None, None
        
        # Estimate grid height based on expected aspect ratio
        aspect = self.expected_cols / self.expected_rows
        grid_w = w
        grid_h = int(grid_w / aspect)
        if best_y + grid_h > h:
            grid_h = h - best_y
        grid_x = 0
        grid_y = best_y
        
        grid_rect = (grid_x, grid_y, grid_w, grid_h)
        calibration = build_calibration(frame, grid_rect, self.expected_cols, self.expected_rows)
        return grid_rect, calibration
    
    def _score_row(self, row_colors):
        """Score how well a row matches the 8-color calibration pattern."""
        if len(row_colors) < 5:
            return 0
        refs = [COLORS[i] for i in range(8)]
        matches = 0
        used = set()
        for rc in row_colors:
            best_i = None
            best_dist = float('inf')
            for i, ref in enumerate(refs):
                if i in used:
                    continue
                dist = sum((a - b) ** 2 for a, b in zip(rc, ref))
                if dist < best_dist:
                    best_dist = dist
                    best_i = i
            if best_i is not None and best_dist < 10000:
                matches += 1
                used.add(best_i)
        return matches


def decode_frame(frame, grid_rect, calibration, grid_cols, grid_rows):
    """Decode symbols from a single BGR OpenCV frame using vectorized classification."""
    return decode_grid_vectorized(frame, grid_rect, calibration, grid_cols, grid_rows)


class FrameGrabber(threading.Thread):
    def __init__(self, cap, max_queue=2):
        super().__init__(daemon=True)
        self.cap = cap
        self.queue = queue.Queue(maxsize=max_queue)
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            # Drop old frames if queue is full
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put(frame)

    def get(self, timeout=0.1):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self.running = False


class Receiver:
    def __init__(self, camera_id=0, grid_cols=100, grid_rows=60, fps=30):
        self.camera_id = camera_id
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.fps = fps
        self.grid_detector = GridDetector(grid_cols, grid_rows)
        self.calibration = None
        self.grid_rect = None
        self.stats = FrameStats()
        self.received_packets = {}
        self.reconstructed_data = bytearray()
        self.last_decoded_text = ""
        self.running = False
        self.lock = threading.Lock()
    
    def run(self, timeout=None):
        """Run receiver loop."""
        cap = None
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(self.camera_id, backend)
            if cap.isOpened():
                print(f"Camera opened with backend {backend}")
                break
            cap.release()
            cap = None
        
        if cap is None:
            print(f"ERROR: Cannot open camera {self.camera_id}")
            print("Try a different camera index with --camera 1")
            return self.stats.report()
        
        # Match capture size to sender window for simpler mapping
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self.stats.start()
        self.running = True
        frame_idx = 0
        start_time = time.time()
        
        print(f"Receiver: {self.grid_cols}x{self.grid_rows} grid, {self.fps} FPS")
        print("Press 'q' to quit, 'c' to force recalibrate")
        if timeout:
            print(f"Auto-exit in {timeout}s")
        
        cv2.namedWindow('OFT Receiver', cv2.WINDOW_NORMAL)
        
        # Step 1: Detect grid region first
        print("Waiting for grid detection...")
        grid_detected = False
        while self.running and not grid_detected:
            if timeout is not None and (time.time() - start_time) > timeout:
                print(f"[TIMEOUT] Exiting after {timeout}s")
                break
            
            ret, frame = cap.read()
            if not ret:
                if frame_idx % 30 == 0:
                    print("[WARN] Frame capture failed")
                continue
            
            frame_idx += 1
            grid_rect, calibration = self.grid_detector.detect_grid(frame)
            if grid_rect is not None:
                self.grid_rect = grid_rect
                print(f"Grid detected: {grid_rect}")
                grid_detected = True
            
            # Show preview
            display = frame.copy()
            cv2.putText(display, f"Detecting grid... Frame {frame_idx}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('OFT Receiver', display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                break
        
        # Step 2: Sequential color calibration
        if self.running and self.grid_rect is not None:
            print("\n=== SEQUENTIAL COLOR CALIBRATION ===")
            print("Make sure sender is showing calibration mode (--calibration)")
            print("Receiver will measure each color in order: 0-7")
            print("Each color shown for 2 seconds, receiver measures for 1.5s each")
            time.sleep(2)  # Give user time to switch sender to calibration mode
            
            # Camera warmup: drain stale frames
            print("Warming up camera...")
            for i in range(30):
                ret, f = cap.read()
                if not ret:
                    print(f"  warmup frame {i} failed")
                elif i == 0:
                    print(f"  first warmup frame shape: {f.shape}")
            print("Warmup complete")
            
            self.calibration = self._calibrate_colors_direct(cap)
            
            if self.calibration is not None:
                print("\nCalibration complete!")
                cal_preview = [tuple(int(x) for x in self.calibration[i]) for i in range(8)]
                print(f"Learned colors: {cal_preview}")
                print("Starting decode...")
            else:
                print("\nWARNING: Calibration failed, using default colors")
                self.calibration = build_calibration(None, self.grid_rect, self.grid_cols, self.grid_rows)
                print("Starting decode with default colors...")
        
        # Step 3: Normal decoding loop
        while self.running:
            # Timeout check
            if timeout is not None and (time.time() - start_time) > timeout:
                print(f"[TIMEOUT] Exiting after {timeout}s")
                break
            
            ret, frame = cap.read()
            if not ret:
                if frame_idx % 30 == 0:
                    print("[WARN] Frame capture failed")
                continue
            
            frame_idx += 1
            
            # Print heartbeat every 30 frames
            if frame_idx % 30 == 0:
                print(f"[HEARTBEAT] Frame {frame_idx}, grid={self.grid_rect is not None}, calib={self.calibration is not None}")
            
            # Periodically detect grid only if lost
            if self.grid_rect is None:
                grid_rect, calibration = self.grid_detector.detect_grid(frame)
                if grid_rect is not None:
                    self.grid_rect = grid_rect
                    print(f"Grid re-detected: {grid_rect}")
            
            symbols = []
            if self.grid_rect is not None and self.calibration is not None:
                symbols = decode_frame(
                    frame, self.grid_rect, self.calibration,
                    self.grid_cols, self.grid_rows
                )
            
            if symbols:
                # Skip calibration row (first 8)
                data_symbols = symbols[8:]
                payload_bytes = bytes(data_symbols)
                
                # Try to parse packet
                packet = parse_packet(payload_bytes)
                if packet:
                    self.stats.crc_ok += 1
                    fid = packet['frame_id']
                    if fid not in self.received_packets:
                        self.received_packets[fid] = packet
                        if fid == len(self.reconstructed_data) // (self.grid_cols * self.grid_rows - 8 - 16):
                            self.reconstructed_data.extend(packet['payload'])
                            text = symbols_to_text(self._get_all_symbols())
                            if text and text != self.last_decoded_text:
                                print(f"Decoded: {text}")
                                self.last_decoded_text = text
                else:
                    self.stats.crc_fail += 1
                
                self.stats.frames_received += 1
                self.stats.bits_received += len(data_symbols) * 3
            
            # Display
            display = frame.copy()
            if self.grid_rect is not None:
                gx, gy, gw, gh = self.grid_rect
                cv2.rectangle(display, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
                # Highlight calibration row
                if self.calibration is not None:
                    cal_y = gy
                    cal_h = max(20, gh // (self.grid_rows + 1))
                    cv2.rectangle(display, (gx, cal_y), (gx + gw, cal_y + cal_h), (0, 0, 255), 1)
                    # Draw color swatches (convert stored RGB calibration to BGR for OpenCV)
                    for i in range(min(8, len(self.calibration))):
                        cx = gx + i * (gw // 8)
                        cw = gw // 8
                        r, g, b = (int(x) for x in self.calibration[i])
                        cv2.rectangle(display, (cx, cal_y), (cx + cw, cal_y + cal_h), (b, g, r), -1)
                        cv2.rectangle(display, (cx, cal_y), (cx + cw, cal_y + cal_h), (255, 255, 255), 1)
            
            # Add debug text
            cv2.putText(display, f"Frame: {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, f"Grid: {self.grid_rect is not None}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if self.grid_rect is not None and symbols:
                data_syms = symbols[8:16]
                sym_text = ''.join(str(s) for s in data_syms)
                cv2.putText(display, f"Symbols: {sym_text}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('OFT Receiver', display)
            
            # Debug: print calibration and decode status
            if self.grid_rect is not None and self.calibration is not None and frame_idx % 30 == 0:
                cal_preview = [tuple(int(x) for x in self.calibration[i]) for i in range(min(8, len(self.calibration)))]
                print(f"[DEBUG] Grid: {self.grid_rect} Calib[0..7]: {cal_preview}")
                if symbols:
                    data_syms = symbols[8:16]
                    print(f"[DEBUG] First 8 data symbols: {data_syms}")
                    packet = parse_packet(bytes(data_syms))
                    print(f"[DEBUG] CRC status: {'OK' if packet else 'FAIL'}")
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                break
            elif key == ord('c'):
                self.grid_rect = None
                self.calibration = None
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Report
        stats = self.stats.report()
        print("\n=== Receiver Stats ===")
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.3f}")
            else:
                print(f"  {k}: {v}")
        if self.last_decoded_text:
            print(f"Last decoded text: {self.last_decoded_text}")
        return stats
    
    def _get_all_symbols(self):
        symbols = []
        for fid in sorted(self.received_packets.keys()):
            p = self.received_packets[fid]
            for b in p['payload']:
                symbols.append(b)
        return symbols

    def _calibrate_colors(self, grabber, display_scale=1.0):
        """Sequential color calibration.
        
        Shows colors 0-7 one at a time on sender.
        Receiver measures each color from the grid.
        Returns calibration array of shape (8, 3) or None if failed.
        """
        calibration = np.zeros((8, 3), dtype=np.float32)
        samples_per_color = 20  # ~0.7s at 30 FPS, faster
        max_wait = 8.0  # max seconds per color
        
        for color_idx in range(8):
            print(f"\nCalibrating color {color_idx}: {COLOR_NAMES[color_idx]}")
            print(f"  Measuring for up to {max_wait:.1f}s...")
            
            samples = []
            color_start = time.time()
            for s_idx in range(samples_per_color):
                if time.time() - color_start > max_wait:
                    print(f"  Timeout after {max_wait:.1f}s, using {len(samples)} samples")
                    break
                
                frame = grabber.get(timeout=0.5)
                if frame is None:
                    if s_idx % 10 == 0:
                        print(f"  frame None at sample {s_idx}")
                    continue
                
                # Sample center of grid area for this color
                with self.lock:
                    if self.grid_rect is None:
                        if s_idx % 10 == 0:
                            print(f"  grid_rect None at sample {s_idx}")
                        continue
                    gx, gy, gw, gh = self.grid_rect
                
                # Sample center region - larger area for better averaging
                sample_size = min(gw, gh) // 3
                cx = gx + gw // 2
                cy = gy + gh // 2
                roi = frame[cy - sample_size//2:cy + sample_size//2,
                           cx - sample_size//2:cx + sample_size//2]
                
                if roi.size > 0:
                    # Convert BGR median to RGB to match COLORS & classify_color
                    color_bgr = np.median(roi, axis=(0, 1))
                    samples.append(color_bgr[[2, 1, 0]])
                
                if s_idx % 10 == 0:
                    print(f"  sample {s_idx}/{samples_per_color}, collected={len(samples)}")
            
            if s_idx % 10 == 0 and s_idx > 0:
                print(f"  ... {s_idx} frames processed, {len(samples)} samples")
            
            if len(samples) < 5:
                print(f"  WARNING: Only {len(samples)} samples for color {color_idx}")
                return None
            
            calibration[color_idx] = np.median(samples, axis=0)
            print(f"  Learned: {tuple(int(x) for x in calibration[color_idx])}")
        
        return calibration

    def _calibrate_colors_direct(self, cap):
        """Sequential color calibration using direct cap.read().
        
        Shows colors 0-7 one at a time on sender.
        Receiver measures each color from the grid.
        Returns calibration array of shape (8, 3) or None if failed.
        """
        calibration = np.zeros((8, 3), dtype=np.float32)
        samples_per_color = 20
        max_wait = 8.0
        
        for color_idx in range(8):
            print(f"\nCalibrating color {color_idx}: {COLOR_NAMES[color_idx]}")
            print(f"  Measuring for up to {max_wait:.1f}s...")
            
            samples = []
            color_start = time.time()
            for s_idx in range(samples_per_color):
                if time.time() - color_start > max_wait:
                    print(f"  Timeout after {max_wait:.1f}s, using {len(samples)} samples")
                    break
                
                ret, frame = cap.read()
                if not ret:
                    if s_idx % 10 == 0:
                        print(f"  frame read failed at sample {s_idx}")
                    continue
                
                if self.grid_rect is None:
                    if s_idx % 10 == 0:
                        print(f"  grid_rect None at sample {s_idx}")
                    continue
                
                gx, gy, gw, gh = self.grid_rect
                sample_size = min(gw, gh) // 3
                cx = gx + gw // 2
                cy = gy + gh // 2
                roi = frame[cy - sample_size//2:cy + sample_size//2,
                           cx - sample_size//2:cx + sample_size//2]
                
                if roi.size > 0:
                    # Convert BGR median to RGB to match COLORS & classify_color
                    color_bgr = np.median(roi, axis=(0, 1))
                    samples.append(color_bgr[[2, 1, 0]])
                
                if s_idx % 10 == 0:
                    print(f"  sample {s_idx}/{samples_per_color}, collected={len(samples)}")
            
            if len(samples) < 5:
                print(f"  WARNING: Only {len(samples)} samples for color {color_idx}")
                return None
            
            calibration[color_idx] = np.median(samples, axis=0)
            print(f"  Learned: {tuple(int(x) for x in calibration[color_idx])}")
        
        return calibration


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='OFT Receiver')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--grid', default='100x60', help='Grid size WxH')
    parser.add_argument('--fps', type=int, default=30, choices=[15, 30, 60, 120])
    parser.add_argument('--timeout', type=int, default=0, help='Auto-exit after N seconds, 0=forever')
    args = parser.parse_args()
    
    cols, rows = map(int, args.grid.split('x'))
    receiver = Receiver(args.camera, cols, rows, args.fps)
    stats = receiver.run(timeout=args.timeout or None)
    
    # Print final result
    if stats.get('crc_ok', 0) > 0:
        print(f"\nDecoded text: {receiver.last_decoded_text}")
    sys.exit(0)
