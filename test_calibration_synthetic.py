"""Standalone test of calibration loop with synthetic frames."""
import sys, os, time, threading, queue, numpy as np, cv2

sys.path.insert(0, os.getcwd())

from receiver.main import Receiver

# Create a fake grabber that sends solid-color frames
class FakeGrabber:
    def __init__(self, color):
        self.color = np.array(color, dtype=np.uint8)
        self.frame = np.full((480, 640, 3), self.color, dtype=np.uint8)
        self.q = queue.Queue(maxsize=2)
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
    def _loop(self):
        while self.running:
            try:
                self.q.put_nowait(self.frame.copy())
            except queue.Full:
                pass
            time.sleep(1/30)
    def get(self, timeout=0.5):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None
    def stop(self):
        self.running = False
        self.t.join(timeout=1)

if __name__ == "__main__":
    # Patch receiver to skip camera open and grid detection
    r = Receiver.__new__(Receiver)
    r.grid_cols = 80
    r.grid_rows = 40
    r.fps = 30
    r.grid_detector = None
    r.calibration = None
    r.grid_rect = (0, 0, 640, 480)
    r.lock = threading.Lock()
    r.stats = type('S', (), {'start': lambda *a: None, 'report': lambda *a: {}})()
    r.received_packets = {}
    r.reconstructed_data = bytearray()
    r.last_decoded_text = ''
    r.running = True

    # Test each color
    for cidx in range(8):
        print(f"\nTesting synthetic color {cidx}...")
        fake = FakeGrabber([255 * cidx // 7 if i == cidx % 3 else 0 for i in range(3)])
        cal = r._calibrate_colors(fake, display_scale=1.0)
        fake.stop()
        if cal is not None:
            print(f"  OK -> {tuple(int(x) for x in cal[cidx])}")
        else:
            print("  FAILED")

    print("\nStandalone calibration test complete.")
