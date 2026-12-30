"""Sender: renders 8-color grid from packets and displays at target FPS."""

import struct
import time
import threading
import queue
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pygame

from shared.constants import (
    COLORS, COLOR_NAMES, MODE_BUDGET, MODE_MID, MODE_HIGH, MODE_ULTRA,
    DEFAULT_GRID_COLS, DEFAULT_GRID_ROWS, FPS_OPTIONS, HEADER_SIZE, CRC_SIZE,
    MIN_CELL_SIZE,
)
from shared.protocol import build_packet, encode_payload, text_to_symbols
from shared.colorspace import build_calibration


class Sender:
    def __init__(self, grid_cols=100, grid_rows=60, fps=30, mode=MODE_MID):
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.fps = fps
        self.mode = mode
        self.frame_id = 0
        self.symbols = []
        self.total_symbols = 0
        self.running = False
        self.packets = []  # list of (packet_bytes, symbols)
        self.calibration = None  # list of 8 RGB tuples
        self.current_symbol_idx = 0
        self.lock = threading.Lock()
        self.pending_queue = queue.Queue()

    def set_data(self, data: bytes):
        """Set binary data to transmit and packetize."""
        self.packets = []
        # Split into chunks that fit in one frame
        # Each frame can hold: grid_cols * grid_rows symbols
        symbols_per_frame = self.grid_cols * self.grid_rows
        # Reserve first row for calibration (8 colors)
        symbols_per_frame -= 8
        if symbols_per_frame <= 0:
            raise ValueError("Grid too small for data")
        # Encode all payloads into symbols
        all_symbols = encode_payload(data)
        # Pad to multiple of symbols_per_frame
        while len(all_symbols) % symbols_per_frame != 0:
            all_symbols.append(0)
        total_frames = len(all_symbols) // symbols_per_frame
        for frame_id in range(total_frames):
            start = frame_id * symbols_per_frame
            end = start + symbols_per_frame
            frame_symbols = all_symbols[start:end]
            # Build packet
            payload = bytes(frame_symbols)  # raw symbol bytes for now
            packet = build_packet(self.mode, frame_id, total_frames, payload)
            self.packets.append((packet, frame_symbols))
        self.total_symbols = len(all_symbols)
        self.current_symbol_idx = 0
        self.frame_id = 0

    def set_text(self, text: str):
        """Transmit a text string."""
        data = text.encode('utf-8')
        self.set_data(data)

    def get_frame_symbols(self) -> list[int]:
        """Get symbols for the next frame."""
        if self.frame_id >= len(self.packets):
            return [0] * (self.grid_cols * self.grid_rows)
        _, frame_symbols = self.packets[self.frame_id]
        self.frame_id += 1
        return frame_symbols

    def reset(self):
        """Reset transmission to start."""
        self.frame_id = 0


COLOR_LUT_RGB = np.array([COLORS[i] for i in range(8)], dtype=np.uint8)


def create_frame_array(grid_cols, grid_rows, symbols, calibration=None):
    """Create a numpy array (RGB, shape HxWx3) for one frame using vectorized LUT."""
    total_cells = grid_cols * grid_rows
    sym_arr = np.zeros(total_cells, dtype=np.uint8)
    copy_len = min(len(symbols), total_cells)
    if copy_len > 0:
        sym_arr[:copy_len] = np.asarray(symbols[:copy_len], dtype=np.uint8) & 0x07
    if calibration is not None and total_cells >= 8:
        sym_arr[:8] = np.arange(8, dtype=np.uint8)
    return COLOR_LUT_RGB[sym_arr.reshape(grid_rows, grid_cols)]


def create_frame_with_border(grid_cols, grid_rows, symbols, border=2, calibration=None):
    """Create frame array with a visible border and calibration row highlight."""
    arr = create_frame_array(grid_cols, grid_rows, symbols, calibration)
    # Add a white border around the grid
    arr[:border, :] = 255
    arr[-border:, :] = 255
    arr[:, :border] = 255
    arr[:, -border:] = 255
    # Highlight calibration row if present
    if calibration is not None:
        arr[border:border+2, :] = 128  # gray indicator above calibration
    return arr


def run_sender(grid_cols=100, grid_rows=60, fps=30, mode=MODE_MID, text="HELLO WORLD", fullscreen=False, display_scale=1.0, test_color=None, calibration=False):
    """Run the sender in a pygame window.
    
    Args:
        test_color: If set, send only this single color index (0-7) for calibration testing.
        calibration: If True, run sequential color calibration mode (0-7, one at a time).
    """
    pygame.init()
    pygame.display.set_caption(f"OFT Sender {fps}FPS {grid_cols}x{grid_rows}")
    
    # Window size: each cell scaled up
    cell_w = max(MIN_CELL_SIZE, int(12 * display_scale))
    cell_h = max(MIN_CELL_SIZE, int(12 * display_scale))
    win_w = grid_cols * cell_w
    win_h = grid_rows * cell_h
    
    flags = pygame.FULLSCREEN if fullscreen else 0
    screen = pygame.display.set_mode((win_w, win_h), flags)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    
    sender = Sender(grid_cols, grid_rows, fps, mode)
    sender.set_text(text)
    
    running = True
    frame_count = 0
    start_time = time.perf_counter()
    errors = []
    
    print(f"Sender: {grid_cols}x{grid_rows} @ {fps} FPS | Mode {mode}")
    print(f"Grid cell size: {cell_w}x{cell_h}px")
    print(f"Pixels per frame: {win_w}x{win_h}")
    print(f"Symbols per frame: {grid_cols * grid_rows - 8}")
    symbols_per_frame = grid_cols * grid_rows - 8
    theoretical_kbps = (symbols_per_frame * 3 * fps) / 1024
    print(f"Theoretical raw: {theoretical_kbps:.1f} KB/s")
    
    if calibration:
        print("CALIBRATION MODE: showing colors 0-7 sequentially")
        print("Each color shown for 2 seconds")
    elif test_color is not None:
        print(f"TEST MODE: sending only color {test_color} ({COLOR_NAMES[test_color]})")
    
    print("Press ESC to exit.")
    
    # Calibration mode state
    cal_color_idx = 0
    cal_start_time = time.perf_counter()
    cal_duration = 2.0  # seconds per color
    cal_done = False

    # Reuse a single offscreen surface across frames
    grid_surface = pygame.Surface((win_w, win_h))
    border = 2
    marker_size = max(20, cell_w * 2)
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    sender.reset()
                    frame_count = 0
                    start_time = time.perf_counter()
                    errors = []
        
        # Get symbols for this frame
        if calibration and not cal_done:
            # Sequential color calibration: show one color at a time
            elapsed = time.perf_counter() - cal_start_time
            if elapsed >= cal_duration:
                cal_start_time = time.perf_counter()
                cal_color_idx += 1
                if cal_color_idx >= 8:
                    cal_color_idx = 0
                    cal_done = True
                    print("Calibration complete, switching to message mode")
            
            if not cal_done:
                current_color = cal_color_idx
                symbols = [current_color] * (grid_cols * grid_rows)
            else:
                symbols = sender.get_frame_symbols()
        elif test_color is not None:
            symbols = [test_color] * (grid_cols * grid_rows)
        else:
            symbols = sender.get_frame_symbols()
            # Prepend calibration row symbols [0..7]
            symbols = list(range(8)) + symbols
        
        # Render grid using vectorized NumPy LUT -> pygame surface scaling
        grid_surface.fill((40, 40, 40))

        # Draw border
        pygame.draw.rect(grid_surface, (200, 200, 200), (0, 0, win_w, border))
        pygame.draw.rect(grid_surface, (200, 200, 200), (0, win_h - border, win_w, border))
        pygame.draw.rect(grid_surface, (200, 200, 200), (0, 0, border, win_h))
        pygame.draw.rect(grid_surface, (200, 200, 200), (win_w - border, 0, border, win_h))

        data_start_y = border

        if calibration:
            bar_height = max(24, cell_h * 2)
            bar_y = 0
            seg_w = (win_w - 2 * border) // 8
            for i in range(8):
                pygame.draw.rect(grid_surface, COLORS[i], (border + i * seg_w, bar_y, seg_w, bar_height))
            data_start_y = bar_y + bar_height
        else:
            for i in range(8):
                pygame.draw.rect(grid_surface, COLORS[i], (border + i * cell_w, data_start_y, cell_w, cell_h))
            data_start_y += cell_h

        frame_rgb = create_frame_array(grid_cols, grid_rows, symbols)
        # pygame.surfarray expects (W, H, 3) ordering
        small_surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
        scaled_surf = pygame.transform.scale(small_surf, (grid_cols * cell_w, grid_rows * cell_h))
        grid_surface.blit(scaled_surf, (border, data_start_y))

        # Fixed white corner markers for camera lock (drawn on top so always visible)
        pygame.draw.rect(grid_surface, (255, 255, 255), (0, 0, marker_size, marker_size))
        pygame.draw.rect(grid_surface, (255, 255, 255), (win_w - marker_size, 0, marker_size, marker_size))
        pygame.draw.rect(grid_surface, (255, 255, 255), (0, win_h - marker_size, marker_size, marker_size))
        pygame.draw.rect(grid_surface, (255, 255, 255), (win_w - marker_size, win_h - marker_size, marker_size, marker_size))
        
        screen.blit(grid_surface, (0, 0))
        
        # Overlay info
        elapsed = time.perf_counter() - start_time
        if elapsed > 0:
            measured_fps = frame_count / elapsed
        else:
            measured_fps = 0
        
        if calibration:
            info = f"CALIBRATING: Color {cal_color_idx} ({COLOR_NAMES[cal_color_idx]}) | {measured_fps:.1f} FPS"
        elif test_color is not None:
            info = f"TEST: Color {test_color} ({COLOR_NAMES[test_color]}) | {measured_fps:.1f} FPS"
        else:
            info = f"Frame: {sender.frame_id}/{len(sender.packets)} FPS: {measured_fps:.1f}"
        
        txt = font.render(info, True, (255, 255, 255))
        screen.blit(txt, (10, 10))
        
        # Draw current color indicator in calibration mode
        if calibration:
            ind_x = win_w - 60
            ind_y = 10
            pygame.draw.rect(screen, COLORS[cal_color_idx], (ind_x, ind_y, 50, 30))
            pygame.draw.rect(screen, (255, 255, 255), (ind_x, ind_y, 50, 30), 2)
        
        pygame.display.flip()
        clock.tick(fps)
        frame_count += 1
    
    pygame.quit()
    return errors


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='OFT Sender')
    parser.add_argument('--text', default='HELLO WORLD', help='Text to send')
    parser.add_argument('--grid', default='100x60', help='Grid size WxH')
    parser.add_argument('--fps', type=int, default=30, choices=[15, 30, 60, 120])
    parser.add_argument('--mode', type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--test-color', type=int, default=None, choices=range(8), help='Send only this color index')
    parser.add_argument('--calibration', action='store_true', help='Run sequential color calibration mode')
    args = parser.parse_args()
    
    cols, rows = map(int, args.grid.split('x'))
    run_sender(cols, rows, args.fps, args.mode, args.text, args.fullscreen, args.scale, args.test_color, args.calibration)
