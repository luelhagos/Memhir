"""Grab one frame from the RTSP camera (or any video URL/file), save it as
crop_preview.jpg, and print the frame size, so the MEMHIR_CROP box can be chosen by eye.

    MEMHIR_RTSP_URL=rtsp://user:pass@192.168.1.20:554/stream1 python scripts/pick_crop.py
    python scripts/pick_crop.py --url rtsp://... --crop 200,80,1500,900   # also saves crop_preview_cropped.jpg

Open crop_preview.jpg in any image viewer, read off the top-left corner and the
width/height of the sheet of paper in pixels, and put them in .env as MEMHIR_CROP=x,y,w,h.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources.rtsp_source import RtspSource, apply_crop, looks_grayscale, parse_crop, to_jpeg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("MEMHIR_RTSP_URL", ""))
    ap.add_argument("--crop", default=os.environ.get("MEMHIR_CROP", ""), help="x,y,w,h to preview as well")
    ap.add_argument("--out", default="crop_preview.jpg")
    ap.add_argument("--timeout", type=float, default=15.0)
    args = ap.parse_args()
    if not args.url:
        sys.exit("give --url or set MEMHIR_RTSP_URL")

    source = RtspSource(args.url).start()
    frame, _ = source.wait_for_frame(args.timeout)
    source.stop()
    if frame is None:
        sys.exit(f"no frame within {args.timeout:.0f} s: check the URL, the camera account, and that laptop and camera share a network")

    h, w = frame.shape[:2]
    Path(args.out).write_bytes(to_jpeg(frame, quality=92))
    print(f"frame size: {w} x {h} px (width x height); saved {args.out}")
    if looks_grayscale(frame):
        print("warning: the picture is grey; the camera may be in IR / night mode. Turn night vision off in the Tapo app.")
    crop = parse_crop(args.crop)
    if crop:
        cropped = apply_crop(frame, crop)
        out = Path(args.out).with_name(Path(args.out).stem + "_cropped.jpg")
        out.write_bytes(to_jpeg(cropped, quality=92))
        ch, cw = cropped.shape[:2]
        print(f"crop {crop} -> {cw} x {ch} px; saved {out}")
    else:
        print("choose the paper's box in the picture and set MEMHIR_CROP=x,y,w,h (pixels, top-left corner then width and height)")


if __name__ == "__main__":
    main()
