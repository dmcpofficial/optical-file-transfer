import os
import sys
import time
import cv2
import numpy as np

from protocol import prepare_frame_symbols
from layout import draw_frame

# Let's define the configuration for each mode
MODE_CONFIGS = {
    1: {"name": "BUDGET", "fps": 15, "cols": 100, "rows": 60},
    2: {"name": "MID",    "fps": 30, "cols": 200, "rows": 100},
    3: {"name": "HIGH",   "fps": 60, "cols": 200, "rows": 100},
    4: {"name": "ULTRA",  "fps": 120, "cols": 200, "rows": 100},
}

def get_max_payload(cols: int, rows: int) -> int:
    """Calculates the maximum payload size (in bytes) that fits in a single frame's grid."""
    from protocol import HEADER_SIZE, BLOCK_TOTAL_SIZE, BLOCK_DATA_SIZE
    N = cols * rows
    E = (N * 3) // 8  # total bytes from 3-bit symbols
    num_blocks = E // BLOCK_TOTAL_SIZE
    if num_blocks == 0:
        return 0
    return (num_blocks * BLOCK_DATA_SIZE) - HEADER_SIZE

class OpticalSender:
    def __init__(self, mode: int = 1, custom_cols: int = None, custom_rows: int = None, custom_fps: int = None):
        if mode not in MODE_CONFIGS:
            raise ValueError(f"Invalid mode: {mode}. Must be 1, 2, 3, or 4.")
        
        cfg = MODE_CONFIGS[mode]
        self.mode = mode
        self.cols = custom_cols if custom_cols is not None else cfg["cols"]
        self.rows = custom_rows if custom_rows is not None else cfg["rows"]
        self.fps = custom_fps if custom_fps is not None else cfg["fps"]
        self.max_symbols = self.cols * self.rows
        self.max_payload_size = get_max_payload(self.cols, self.rows)
        
        print(f"OpticalSender initialized for mode {self.mode} ({cfg['name']}):")
        print(f"  Grid Size: {self.cols}x{self.rows} ({self.max_symbols} cells)")
        print(f"  Max Payload per Frame: {self.max_payload_size} bytes")
        print(f"  Target FPS: {self.fps}")

    def prepare_calibration_symbols(self) -> list[int]:
        """Creates a repeating pattern of colors [0..7] to fill the calibration frame."""
        pattern = []
        while len(pattern) < self.max_symbols:
            pattern.extend([0, 1, 2, 3, 4, 5, 6, 7])
        return pattern[:self.max_symbols]

    def chunk_data(self, data: bytes) -> list[bytes]:
        """Splits arbitrary binary data into chunks that fit into frames."""
        chunks = []
        offset = 0
        while offset < len(data):
            chunk = data[offset : offset + self.max_payload_size]
            chunks.append(chunk)
            offset += self.max_payload_size
        return chunks

    def generate_frames(self, file_data: bytes, width: int = 1280, height: int = 720, calibration_duration_sec: float = 2.0) -> list[np.ndarray]:
        """
        Pre-renders all frames for transmission:
        - Calibration frames (rendered for calibration_duration_sec at the target FPS)
        - Data frames
        Returns a list of rendered OpenCV BGR images.
        """
        frames = []
        
        # 1. Calibration frames
        calib_symbols = self.prepare_calibration_symbols()
        calib_img = draw_frame(width, height, self.cols, self.rows, calib_symbols)
        num_calib_frames = max(5, int(calibration_duration_sec * self.fps))
        
        print(f"Pre-rendering {num_calib_frames} calibration frames...")
        for _ in range(num_calib_frames):
            frames.append(calib_img)
            
        # 2. Data frames
        data_chunks = self.chunk_data(file_data)
        total_frames = len(data_chunks)
        print(f"Payload split into {total_frames} frames. Pre-rendering data frames...")
        
        for idx, chunk in enumerate(data_chunks):
            frame_id = idx + 1 # Frame IDs start at 1
            symbols, _ = prepare_frame_symbols(self.mode, frame_id, total_frames, chunk, self.max_symbols)
            img = draw_frame(width, height, self.cols, self.rows, symbols)
            frames.append(img)
            
        print(f"Successfully pre-rendered {len(frames)} total frames.")
        return frames

    def transmit(self, file_data: bytes, width: int = 1280, height: int = 720, calibration_duration_sec: float = 2.0, loop: bool = False):
        """Displays the transmission frames in an OpenCV window at the target FPS."""
        frames = self.generate_frames(file_data, width, height, calibration_duration_sec)
        
        window_name = f"OPFT Sender - Mode {self.mode} ({self.fps} FPS)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, width, height)
        
        frame_delay = 1.0 / self.fps
        
        print("Starting transmission! Press 'q' in the OpenCV window to exit.")
        
        while True:
            start_time = time.time()
            for idx, frame in enumerate(frames):
                cv2.imshow(window_name, frame)
                
                # We need to wait exactly frame_delay seconds before the next frame
                elapsed = time.time() - start_time
                wait_time = frame_delay - elapsed
                if wait_time > 0:
                    time.sleep(wait_time)
                
                # Check for keyboard input to cancel
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Transmission stopped by user.")
                    cv2.destroyAllWindows()
                    return
                
                start_time = time.time()
                
            if not loop:
                break
                
        cv2.destroyAllWindows()
        print("Transmission completed successfully!")

if __name__ == "__main__":
    # If run directly, let's create a test transmission
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        mode = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    else:
        # Create a dummy 10 KB file
        file_path = "test_10kb.bin"
        if not os.path.exists(file_path):
            with open(file_path, "wb") as f:
                f.write(os.urandom(10 * 1024))
        mode = 1
        
    print(f"Loading transmission file: {file_path}")
    with open(file_path, "rb") as f:
        file_bytes = f.read()
        
    sender = OpticalSender(mode=mode)
    sender.transmit(file_bytes, loop=False)
