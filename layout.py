import cv2
import numpy as np

# BGR representation of the 8 standard colors
COLOR_MAP_BGR = {
    0: (0, 0, 0),       # Black
    1: (0, 0, 255),     # Red
    2: (0, 255, 0),     # Green
    3: (255, 0, 0),     # Blue
    4: (0, 255, 255),   # Yellow
    5: (255, 0, 255),   # Magenta
    6: (255, 255, 0),   # Cyan
    7: (255, 255, 255), # White
}

COLOR_LUT_BGR = np.array([COLOR_MAP_BGR[i] for i in range(8)], dtype=np.uint8)


def draw_finder_pattern(img: np.ndarray, cx: int, cy: int, size: int):
    """
    Draws a robust, QR-code style finder pattern centered at (cx, cy).
    It consists of:
    - An outer black square of width 'size'
    - A middle white square of width 'size * 0.6'
    - An inner black square of width 'size * 0.2'
    """
    half = size // 2
    cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), (0, 0, 0), -1)

    size_mid = int(size * 0.6)
    half_mid = size_mid // 2
    cv2.rectangle(img, (cx - half_mid, cy - half_mid), (cx + half_mid, cy + half_mid), (255, 255, 255), -1)

    size_inner = max(1, int(size * 0.2))
    half_inner = size_inner // 2
    cv2.rectangle(img, (cx - half_inner, cy - half_inner), (cx + half_inner, cy + half_inner), (0, 0, 0), -1)


def draw_grid(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, cols: int, rows: int, symbols: list[int]):
    """
    Vectorized rendering of a cols x rows colored grid using a BGR lookup table
    and nearest-neighbor scaling (much faster than per-cell cv2.rectangle loops).
    """
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0 or cols <= 0 or rows <= 0:
        return

    total_cells = cols * rows
    sym_arr = np.zeros(total_cells, dtype=np.uint8)
    copy_len = min(len(symbols), total_cells)
    if copy_len > 0:
        sym_arr[:copy_len] = np.asarray(symbols[:copy_len], dtype=np.uint8) & 0x07

    grid_small = COLOR_LUT_BGR[sym_arr.reshape(rows, cols)]
    img[y1:y2, x1:x2] = cv2.resize(grid_small, (width, height), interpolation=cv2.INTER_NEAREST)


def draw_frame(width: int, height: int, cols: int, rows: int, symbols: list[int],
               margin: int = 50, finder_size: int = 60, grid_padding: int = 10) -> np.ndarray:
    """
    Renders a full transmission frame:
    - Solid white background
    - 4 finder patterns at the corners
    - Data grid in the center
    """
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    tl_center = (margin, margin)
    tr_center = (width - margin, margin)
    bl_center = (margin, height - margin)
    br_center = (width - margin, height - margin)

    draw_finder_pattern(img, *tl_center, finder_size)
    draw_finder_pattern(img, *tr_center, finder_size)
    draw_finder_pattern(img, *bl_center, finder_size)
    draw_finder_pattern(img, *br_center, finder_size)

    offset = finder_size // 2 + grid_padding
    x1 = margin + offset
    y1 = margin + offset
    x2 = width - margin - offset
    y2 = height - margin - offset

    draw_grid(img, x1, y1, x2, y2, cols, rows, symbols)
    cv2.rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (128, 128, 128), 1)

    return img


if __name__ == "__main__":
    import random
    test_symbols = [random.randint(0, 7) for _ in range(100 * 60)]
    frame = draw_frame(1280, 720, 100, 60, test_symbols)
    print("Frame rendered successfully, shape:", frame.shape)
    cv2.imwrite("test_frame.png", frame)
    print("Test frame saved to test_frame.png")
