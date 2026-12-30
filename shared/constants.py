"""Shared constants and color definitions for Optical File Transfer."""

# 8-color encoding: each color = 3 bits
COLORS = {
    0: (0, 0, 0),       # Black   -> 000
    1: (255, 0, 0),     # Red     -> 001
    2: (0, 255, 0),     # Green   -> 010
    3: (0, 0, 255),     # Blue    -> 011
    4: (255, 255, 0),   # Yellow  -> 100
    5: (255, 0, 255),   # Magenta -> 101
    6: (0, 255, 255),   # Cyan    -> 110
    7: (255, 255, 255), # White   -> 111
}

COLOR_NAMES = {
    0: 'black',
    1: 'red',
    2: 'green',
    3: 'blue',
    4: 'yellow',
    5: 'magenta',
    6: 'cyan',
    7: 'white',
}

# Packet protocol fields
MAGIC = b'OFTR'  # Optical File Transfer
VERSION = 1
MODE_BUDGET = 1
MODE_MID = 2
MODE_HIGH = 3
MODE_ULTRA = 4

# Frame structure offsets
# All multi-byte fields are big-endian unsigned integers
# MAGIC (4) | VERSION (1) | MODE (1) | FRAME_ID (4) | TOTAL_FRAMES (4) | PAYLOAD_LENGTH (2) | PAYLOAD (N) | CRC32 (4)
HEADER_SIZE = 4 + 1 + 1 + 4 + 4 + 2  # 16 bytes before payload
CRC_SIZE = 4

# Minimum cell size in pixels for reliable detection
MIN_CELL_SIZE = 8

# Grid defaults
DEFAULT_GRID_COLS = 100
DEFAULT_GRID_ROWS = 60

# FPS targets
FPS_OPTIONS = [15, 30, 60, 120]
