"""RTSP camera mode, tested without a camera.

OpenCV opens a video file with the same API as an RTSP URL, so this script
builds a short video from the saved test photos, points MEMHIR_RTSP_URL at it,
and checks:

  a1. sources.rtsp_source: frames arrive, the crop is applied, the stream's end
      triggers a reconnect, grey frames are recognised (IR warning), JPEG encode works.
  a2. end to end: a real server started with MEMHIR_SOURCE=rtsp serves /source and
      /frame.jpg; the frame decodes the way /check would decode it. With --live the
      frame is also POSTed to /check (one Gemini call) and must come back judged.
  b.  browser mode unchanged: scripts/test_verify.py (offline) and, when a browser-mode
      server is running on :8000 and google-chrome is installed, scripts/test_page.py.

    python scripts/test_rtsp_source.py           # offline parts
    python scripts/test_rtsp_source.py --live    # plus one /check through the pipeline
"""

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sources.rtsp_source import RtspSource, apply_crop, looks_grayscale, parse_crop, to_jpeg  # noqa: E402

PHOTOS = [ROOT / "test_images" / "test2_f.jpeg", ROOT / "test_images" / "camera_auto1.jpeg",
          ROOT / "test_images" / "New_test_images" / "1.jpeg"]
PHOTOS = [p for p in PHOTOS if p.exists()] or sorted((ROOT / "test_images" / "typed").glob("typed_0[1-3].png"))   # the committed pages when the photos are absent
FRAME_W, FRAME_H = 1920, 1080   # the Tapo's 1080p stream
CROP = (300, 60, 1300, 960)
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def letterbox(img, w: int, h: int):
    """Fit a photo inside a w x h frame on a light background, as if it lay under the camera."""
    frame = np.full((h, w, 3), 235, dtype=np.uint8)
    scale = min(w / img.shape[1], h / img.shape[0])
    rw, rh = round(img.shape[1] * scale), round(img.shape[0] * scale)
    small = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    x, y = (w - rw) // 2, (h - rh) // 2
    frame[y:y + rh, x:x + rw] = small
    return frame


def make_video(path: Path, seconds_per_photo: int = 2, fps: int = 5) -> list[Path]:
    photos = [p for p in PHOTOS if p.exists()]
    assert photos, "no test photos found under test_images/"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_W, FRAME_H))
    assert writer.isOpened(), "OpenCV could not open a video writer"
    for photo in photos:
        frame = letterbox(cv2.imread(str(photo)), FRAME_W, FRAME_H)
        for _ in range(seconds_per_photo * fps):
            writer.write(frame)
    writer.release()
    return photos


def part_a1(video: Path) -> None:
    print("a1. frame source on a video file")
    source = RtspSource(str(video), crop=CROP, name="test").start()
    frame, ts = source.wait_for_frame(10)
    check(frame is not None, "get_latest_frame returns a frame")
    if frame is not None:
        check(frame.shape[:2] == (CROP[3], CROP[2]), f"crop applied: frame is {frame.shape[1]}x{frame.shape[0]} (MEMHIR_CROP w,h = {CROP[2]},{CROP[3]})")
        check(abs(time.time() - ts) < 5, "timestamp is current")
        check(not looks_grayscale(frame), "colour frame is not flagged as IR")
        jpeg = to_jpeg(frame, max_side=1600)
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        check(decoded is not None and max(decoded.shape[:2]) <= 1600, f"to_jpeg encodes ({len(jpeg) // 1024} KB, max side {max(decoded.shape[:2]) if decoded is not None else '?'})")
    grey = np.repeat(np.random.randint(0, 255, (120, 160, 1), dtype=np.uint8), 3, axis=2)
    check(looks_grayscale(grey), "grey frame is flagged as IR / night mode")
    check(parse_crop("1,2,3,4") == (1, 2, 3, 4) and parse_crop("") is None, "parse_crop")
    try:
        parse_crop("1,2,3")
        check(False, "parse_crop rejects a bad value")
    except ValueError:
        check(True, "parse_crop rejects a bad value")
    check(apply_crop(np.zeros((100, 100, 3), np.uint8), (90, 90, 50, 50)).shape[:2] == (10, 10), "crop is clamped to the frame")
    # the file ends after a few seconds -> the reader must reconnect (and loop the file again)
    deadline = time.monotonic() + 15
    while source.reconnects < 1 and time.monotonic() < deadline:
        time.sleep(0.2)
    check(source.reconnects >= 1, f"reconnects after the stream ends (reconnects={source.reconnects}, frames={source.frames})")
    source.stop()
    check(not source._thread.is_alive(), "stop() ends the thread")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url: str, timeout: float = 30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.headers, r.read()


def part_a2(video: Path, live: bool) -> None:
    print("a2. a server in rtsp mode")
    port = free_port()
    env = dict(os.environ, MEMHIR_SOURCE="rtsp", MEMHIR_RTSP_URL=str(video), MEMHIR_CROP=",".join(map(str, CROP)))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        info = None
        for _ in range(60):
            try:
                info = json.loads(get(base + "/source")[2])
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.5)
        check(info is not None and info.get("source") == "rtsp", f"/source reports rtsp as the default: {info}")
        check(info is not None and info.get("rtsp", {}).get("configured") is True, "/source reports a desk camera configured")
        check(info is not None and info.get("rtsp", {}).get("crop") == list(CROP), "/source reports the crop")
        jpeg = None
        for _ in range(40):
            try:
                status, headers, jpeg = get(base + "/frame.jpg")
                break
            except urllib.error.HTTPError as exc:
                if exc.code != 503:
                    raise
                time.sleep(0.25)
        check(jpeg is not None, "/frame.jpg serves a frame")
        if jpeg:
            check(headers.get("Content-Type") == "image/jpeg" and headers.get("Cache-Control") == "no-store", "image/jpeg, no-store")
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            check(decoded is not None and decoded.shape[1] / decoded.shape[0] - CROP[2] / CROP[3] < 0.01, f"frame is the cropped picture ({decoded.shape[1]}x{decoded.shape[0]})")
            import main
            check(len(main.decode_image(base64.b64encode(jpeg).decode())) > 1000, "decodes the way /check decodes an upload")
            if live:
                body = json.dumps({"image": base64.b64encode(jpeg).decode(), "mode": "step"}).encode()
                req = urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    result = json.load(r)
                check("lines" in result and "summary" in result, f"/check judged the frame: {len(result.get('lines', []))} lines, {result.get('server_ms')} ms, model {result.get('model')}")
                for line in result.get("lines", [])[:6]:
                    print(f"       {line['verdict']:<10} {line['text']}")
            else:
                print("  skip /check (pass --live for one real Gemini call)")
        status, _, page = get(base + "/")
        check(b"startStream" in page and b"chooseSource" in page and b'id="camSource"' in page, "page carries the desk-camera source and the Camera selector")
    finally:
        server.terminate()
        try:
            out = server.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired:
            server.kill()
            out = server.communicate()[0]
        check("Traceback" not in out, "server log has no traceback")
        if "Traceback" in out:
            print(out[-2000:])


def part_b() -> None:
    print("b. browser mode unchanged")
    r = subprocess.run([sys.executable, "scripts/test_verify.py"], cwd=ROOT, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    check(r.returncode == 0, f"scripts/test_verify.py: {last}")
    up = False
    try:
        info = json.loads(get("http://127.0.0.1:8000/source", timeout=3)[2])
        up = info.get("source") == "browser" and not info.get("rtsp", {}).get("configured")
    except Exception:
        pass
    if up and shutil.which("google-chrome"):
        r = subprocess.run([sys.executable, "scripts/test_page.py"], cwd=ROOT, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        check(r.returncode == 0, f"scripts/test_page.py: {last}")
    else:
        print("  skip scripts/test_page.py (needs a browser-mode server on :8000 and google-chrome)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also POST the frame to /check (one Gemini call)")
    ap.add_argument("--keep-video", action="store_true", help="print the test video's path and keep it")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="memhir-rtsp-"))
    video = tmp / "desk.mp4"
    photos = make_video(video)
    print(f"test video: {len(photos)} photos -> {video} ({video.stat().st_size // 1024} KB)")
    part_a1(video)
    part_a2(video, args.live)
    part_b()
    if not args.keep_video:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
