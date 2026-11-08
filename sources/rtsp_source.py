"""RTSP camera as a frame source.

A background thread keeps only the newest frame from an RTSP stream (or any
path cv2.VideoCapture can open, such as a video file in tests) and reconnects
with exponential backoff when the stream drops.

    source = RtspSource("rtsp://user:pass@192.168.1.20:554/stream1", crop=(200, 80, 1500, 900))
    source.start()
    frame, ts = source.get_latest_frame()   # BGR ndarray (already cropped) or None, and time.time() of the grab

Frames are judged by the page exactly as browser-camera frames are: the server
only serves the newest one at /frame.jpg (see main.py).
"""

from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("memhir.rtsp")

BACKOFF_FIRST = 1.0   # seconds before the first reconnect attempt
BACKOFF_MAX = 10.0
GREY_CHANNEL_DIFF = 2.0   # mean |B-G| + |G-R| below this: the picture is grey (night vision / IR mode)

Crop = tuple[int, int, int, int]   # x, y, w, h in pixels of the full frame


def parse_crop(text: str | None) -> Crop | None:
    """'x,y,w,h' -> (x, y, w, h); None or '' -> None. Raises ValueError on anything else."""
    if not text or not text.strip():
        return None
    parts = [int(p) for p in text.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0 or parts[0] < 0 or parts[1] < 0:
        raise ValueError(f"MEMHIR_CROP must be 'x,y,w,h' with positive w and h, got {text!r}")
    return parts[0], parts[1], parts[2], parts[3]


def apply_crop(frame, crop: Crop | None):
    """Crop a frame, clamped to its bounds; the frame itself if crop is None."""
    if crop is None:
        return frame
    x, y, w, h = crop
    fh, fw = frame.shape[:2]
    x, y = min(x, fw - 1), min(y, fh - 1)
    return frame[y:min(y + h, fh), x:min(x + w, fw)]


def looks_grayscale(frame) -> bool:
    """True when the colour channels are (nearly) identical: the camera is in IR / night mode."""
    import numpy as np
    if frame.ndim < 3 or frame.shape[2] < 3:
        return True
    small = frame[::8, ::8].astype("int16")
    diff = np.abs(small[..., 0] - small[..., 1]).mean() + np.abs(small[..., 1] - small[..., 2]).mean()
    return float(diff) < GREY_CHANNEL_DIFF


def to_jpeg(frame, quality: int = 85, max_side: int | None = None) -> bytes:
    import cv2
    if max_side:
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode the frame as JPEG")
    return buf.tobytes()


class RtspSource:
    """Newest-frame-only reader with reconnects. start() returns at once; stop() ends the thread."""

    def __init__(self, url: str, crop: Crop | None = None, name: str = "rtsp"):
        self.url = url
        self.crop = crop
        self.name = name
        self._frame = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reconnects = 0
        self.frames = 0
        self._warned_grey = False
        self._failures = 0

    # ---- public

    def start(self) -> "RtspSource":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"{self.name}-reader", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def get_latest_frame(self):
        """(cropped BGR frame or None, timestamp of the grab in time.time() seconds)."""
        with self._lock:
            frame, ts = self._frame, self._ts
        return (apply_crop(frame, self.crop) if frame is not None else None), ts

    def wait_for_frame(self, timeout: float):
        """Block until a frame exists or timeout passes; returns get_latest_frame()."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame, ts = self.get_latest_frame()
            if frame is not None:
                return frame, ts
            time.sleep(0.05)
        return self.get_latest_frame()

    # ---- the thread

    def _open(self):
        import cv2
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # do not queue old frames: we want the newest
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _run(self) -> None:
        backoff = BACKOFF_FIRST
        while not self._stop.is_set():
            cap = self._open()
            if cap is None:
                self.reconnects += 1
                self._failures += 1
                if self._failures <= 3 or self._failures % 30 == 0:   # quiet when the camera is simply off
                    log.warning("%s: cannot open %s; retrying in %.0f s (attempt %d)", self.name, self._safe_url(), backoff, self._failures)
                self._sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)
                continue
            log.info("%s: connected to %s", self.name, self._safe_url())
            backoff = BACKOFF_FIRST
            self._failures = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                with self._lock:
                    self._frame, self._ts = frame, time.time()
                self.frames += 1
                if not self._warned_grey and self.frames % 30 == 1 and looks_grayscale(frame):
                    log.warning("%s: camera may be in IR mode (grey picture); turn night vision off in the Tapo app", self.name)
                    self._warned_grey = True
            cap.release()
            if not self._stop.is_set():
                self.reconnects += 1
                log.warning("%s: stream dropped; reconnecting in %.0f s (reconnect #%d)", self.name, backoff, self.reconnects)
                self._sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)

    def _sleep(self, seconds: float) -> None:
        self._stop.wait(seconds)

    def _safe_url(self) -> str:
        """The URL without its password, for logs."""
        if "@" in self.url and "://" in self.url:
            scheme, rest = self.url.split("://", 1)
            creds, host = rest.rsplit("@", 1)
            user = creds.split(":", 1)[0]
            return f"{scheme}://{user}:***@{host}"
        return self.url
