"""Write a "messy" version of the typed cases into test_images/messy/: an italic
font, per-character jitter, a slight tilt per line, blur and paper noise.

This is synthetic, not handwriting. It stresses the reading step more than
clean type does, but real handwritten photos are the test that matters.

Usage:  python scripts/make_messy_cases.py
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_typed_cases import CASES

OUT = Path(__file__).resolve().parent.parent / "test_images" / "messy"
FONT_PATH = "/usr/share/fonts/opentype/urw-base35/URWBookman-LightItalic.otf"
random.seed(7)


def draw_line(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """One line, character by character with small random offsets, then tilted."""
    strip = Image.new("L", (820, 110), 255)
    pen = ImageDraw.Draw(strip)
    x = 10
    for char in text:
        pen.text((x, 20 + random.randint(-4, 4)), char, fill=random.randint(20, 60), font=font)
        x += pen.textlength(char, font=font) + random.randint(-2, 3)
    return strip.rotate(random.uniform(-2.5, 2.5), resample=Image.BICUBIC, fillcolor=255, expand=False)


def draw_case(lines: list[str]) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, 58)
    page = Image.new("L", (900, 90 + 115 * len(lines)), 245)
    for row, text in enumerate(lines):
        strip = draw_line(text, font)
        page.paste(strip, (50 + random.randint(0, 40), 50 + 115 * row), mask=strip.point(lambda v: 255 - v))
    page = page.filter(ImageFilter.GaussianBlur(0.7))
    noise = Image.effect_noise(page.size, 10).point(lambda v: v - 128)
    return Image.eval(Image.merge("L", [page]), lambda v: v).convert("RGB") if noise is None else \
        Image.blend(page.convert("RGB"), Image.merge("RGB", [noise, noise, noise]).convert("RGB"), 0.08)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {}
    for number, case in enumerate(CASES, start=1):
        name = f"messy_{number:02d}.jpg"
        draw_case([text for text, _ in case]).save(OUT / name, quality=80)
        labels[name] = [{"text": text, "verdict": verdict} for text, verdict in case]
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    print(f"Wrote {len(CASES)} images and labels.json to {OUT}")


if __name__ == "__main__":
    main()
