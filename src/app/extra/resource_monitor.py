import time

import psutil


class ResourceMonitor:
    """
    Simple resource monitor utility class.
    Uses psutil to capture:
    - Frame rate
    - Frame latency
    - CPU usage
    - RAM usage
    """

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.start_time = time.time()
        self.total_frames = 0
        self.total_latency = 0.0
        self.max_latency = 0.0

    def update_frame(self, frame_latency: float) -> None:
        self.total_frames += 1
        self.total_latency += frame_latency
        if frame_latency > self.max_latency:
            self.max_latency = frame_latency

    def snapshot(self) -> dict:
        now = time.time()
        elapsed = max(1e-6, now - self.start_time)  # Prevent divide by zero issues

        avg_latency = self.total_latency / max(1, self.total_frames)
        avg_fps = self.total_frames / elapsed

        cpu_percent = psutil.cpu_percent(interval=None)
        mem_info = self.process.memory_info()
        rss_mb = mem_info.rss / (1024 * 1024)

        return {
            "frames": self.total_frames,
            "elapsed_sec": elapsed,
            "avg_latency_ms": avg_latency * 1000.0,
            "max_latency_ms": self.max_latency * 1000.0,
            "avg_fps": avg_fps,
            "cpu_percent": cpu_percent,
            "rss_mb": rss_mb,
        }
