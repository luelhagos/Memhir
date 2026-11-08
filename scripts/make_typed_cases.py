"""Write typed (not handwritten) worked solutions with known mistakes into
test_images/typed/, plus their labels.json, for scripts/accuracy_test.py.

They test the judging of steps, not the reading of handwriting.

Usage:  python scripts/make_typed_cases.py
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "test_images" / "typed"
FONT = ImageFont.load_default(size=56)
OK, BAD = "correct", "error"

# Each case: the lines of one solution, top to bottom, with the right verdict
# for each line judged against the line above it.
CASES = [
    [("3x + 5 = 20", OK), ("3x = 15", OK), ("x = 5", OK)],
    [("2x + 6 = 10", OK), ("2x = 10 + 6", BAD), ("2x = 16", OK), ("x = 8", OK)],
    [("5x - 7 = 3x + 9", OK), ("5x - 3x = 9 + 7", OK), ("2x = 16", OK), ("x = 8", OK)],
    [("4(x - 3) = 20", OK), ("4x - 3 = 20", BAD), ("4x = 23", OK), ("x = 23/4", OK)],
    [("-3(x - 4) = 18", OK), ("-3x + 12 = 18", OK), ("-3x = 6", OK), ("x = 2", BAD)],
    [("x/3 + 2 = 5", OK), ("x + 6 = 15", OK), ("x = 9", OK)],
    [("2(3x + 1) - 4 = 16", OK), ("6x + 2 - 4 = 16", OK), ("6x - 2 = 16", OK), ("6x = 14", BAD), ("x = 14/6", OK)],
    [("x^2 + 6x + 9 = 0", OK), ("(x + 3)^2 = 0", OK), ("x = -3", OK)],
    [("(x + 3)^2 = 25", OK), ("x^2 + 9 = 25", BAD), ("x^2 = 16", OK)],
    [("(3/4)x = 9", OK), ("x = 9 * 4/3", OK), ("x = 12", OK)],
    [("12 - 2x = 4", OK), ("-2x = 4 - 12", OK), ("-2x = -8", OK), ("x = -4", BAD)],
    [("9x - 4 = 5x + 12", OK), ("4x = 8", BAD), ("x = 2", OK)],
]


def draw_case(lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (900, 90 + 110 * len(lines)), "white")
    pen = ImageDraw.Draw(img)
    for row, text in enumerate(lines):
        pen.text((90 + 25 * row, 60 + 110 * row), text, fill="black", font=FONT)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {}
    for number, case in enumerate(CASES, start=1):
        name = f"typed_{number:02d}.png"
        draw_case([text for text, _ in case]).save(OUT / name)
        labels[name] = [{"text": text, "verdict": verdict} for text, verdict in case]
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    print(f"Wrote {len(CASES)} images and labels.json to {OUT}")


if __name__ == "__main__":
    main()
