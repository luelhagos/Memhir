"""Synthetic handwritten math lines: image + exact plain-text label, in many hands.

Renders lines a student writes while solving (equations, fractions, square
roots, exponents, substitution lines, operation annotations, arithmetic) with
28 handwriting fonts, then roughs them up: per-glyph jitter and rotation,
slant, stroke weight, pen colour, lined / grid / plain paper, blur, tilt,
uneven light, JPEG. Labels follow the app's plain-text conventions
(prepare_data.tidy), so they match HME100K targets and the SymPy parser.

    python synth_lines.py --n 20000 --out data/synth            # training lines
    python synth_lines.py --n 1000 --out data/synth_test --seed 99
    python synth_lines.py --n 40 --out data/synth_preview --sheet preview.jpg   # a contact sheet to eyeball

Output: <out>/<i>.jpg and <out>.jsonl with {"image", "text", "source": "synth", "font", "paper"}.
Fonts: data/fonts/*.ttf (Google Fonts, OFL). √ ± × ÷ come from DejaVu when the hand lacks them.
"""

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "data" / "fonts"
SYMBOL_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

import sys
sys.path.insert(0, str(HERE))
from prepare_data import tidy  # noqa: E402

# ---------------------------------------------------------------- what to write
# A line is a list of pieces. Each piece: ("text", s) | ("sup", s) | ("frac", num, den)
# | ("sqrt", s) | ("pm",) ; the label is built alongside.

VARS = "xxxxyyzabnt"


def rint(a, b, nonzero=False):
    while True:
        v = random.randint(a, b)
        if v or not nonzero:
            return v


def num(lo=1, hi=20):
    return str(rint(lo, hi))


def coef(v, lo=2, hi=9):
    c = rint(lo, hi)
    return f"{c}{v}", f"{c}{v}"


def frac_piece(n, d):
    """Stacked fraction half the time, inline the other half."""
    if random.random() < 0.5:
        return [("frac", n, d)], (f"{n}/{d}" if n.isdigit() and d.isdigit() else f"({n})/({d})")
    return [("text", f"{n}/{d}")], f"{n}/{d}"


def line_linear():
    v = random.choice(VARS)
    a, b, c = rint(2, 9), rint(1, 15), rint(2, 40)
    kind = random.choice(["abc", "a-bc", "ax=c", "x=c/a", "x=n", "two-sided", "bax"])
    if kind == "abc":
        return [("text", f"{a}{v} + {b} = {c}")], f"{a}{v} + {b} = {c}"
    if kind == "a-bc":
        return [("text", f"{a}{v} - {b} = {c}")], f"{a}{v} - {b} = {c}"
    if kind == "ax=c":
        return [("text", f"{a}{v} = {c}")], f"{a}{v} = {c}"
    if kind == "x=c/a":
        pieces, label = frac_piece(str(c), str(a))
        return [("text", f"{v} = ")] + pieces, f"{v} = {label}"
    if kind == "x=n":
        n = random.choice([str(rint(-12, 12)), f"{rint(1, 9)}.{rint(1, 9)}"])
        return [("text", f"{v} = {n}")], f"{v} = {n}"
    if kind == "two-sided":
        d = rint(2, 9)
        return [("text", f"{a}{v} + {b} = {d}{v} + {c}")], f"{a}{v} + {b} = {d}{v} + {c}"
    return [("text", f"{b} + {a}{v} = {c}")], f"{b} + {a}{v} = {c}"


def line_distribute():
    v = random.choice(VARS)
    a, b, c = rint(2, 9), rint(1, 9), rint(2, 40)
    if random.random() < 0.5:
        return [("text", f"{a}({v} + {b}) = {c}")], f"{a}({v} + {b}) = {c}"
    return [("text", f"{a}{v} + {a * b} = {c}")], f"{a}{v} + {a * b} = {c}"


def line_quadratic():
    v = random.choice("xxxy")
    a, b, c = rint(1, 5), rint(-9, 9, True), rint(-12, 12, True)
    sb, sc = ("+ " if b > 0 else "- ") + str(abs(b)), ("+ " if c > 0 else "- ") + str(abs(c))
    kind = random.choice(["poly", "factored", "formula", "square"])
    if kind == "poly":
        head = f"{v}" if a == 1 else f"{a}{v}"
        return [("text", head), ("sup", "2"), ("text", f" {sb}{v} {sc} = 0")], f"{head}^2 {sb}{v} {sc} = 0"
    if kind == "factored":
        p, q = rint(1, 9), rint(1, 9)
        return [("text", f"({v} + {p})({v} - {q}) = 0")], f"({v} + {p})({v} - {q}) = 0"
    if kind == "square":
        p, r = rint(1, 9), rint(1, 49)
        return [("text", f"({v} - {p})"), ("sup", "2"), ("text", f" = {r}")], f"({v} - {p})^2 = {r}"
    bb, ac4 = abs(b), 4 * a * abs(c)
    inner = f"{bb}^2 - {ac4}" if c > 0 else f"{bb}^2 + {ac4}"
    pieces = [("text", f"{v} = "), ("frac_sqrt", f"-{b} " if b < 0 else f"{-b} ", inner, f"{2 * a}")]
    return pieces, f"{v} = ({-b} +- sqrt({inner})) / ({2 * a})"


def line_fraction():
    v = random.choice(VARS)
    a, b, c = rint(2, 9), rint(1, 9), rint(2, 20)
    kind = random.choice(["x/a+b", "(x+a)/b", "arith", "mixed"])
    if kind == "x/a+b":
        pieces, label = frac_piece(v, str(a))
        return pieces + [("text", f" + {b} = {c}")], f"{label} + {b} = {c}"
    if kind == "(x+a)/b":
        pieces, label = frac_piece(f"{v} + {b}", str(a))
        return pieces + [("text", f" = {c}")], f"{label} = {c}"
    if kind == "arith":
        n1, d1, n2, d2 = rint(1, 9), rint(2, 9), rint(1, 9), rint(2, 9)
        p1, l1 = frac_piece(str(n1), str(d1))
        p2, l2 = frac_piece(str(n2), str(d2))
        p3, l3 = frac_piece(str(n1 * d2 + n2 * d1), str(d1 * d2))
        return p1 + [("text", " + ")] + p2 + [("text", " = ")] + p3, f"{l1} + {l2} = {l3}"
    p1, l1 = frac_piece(f"{a}{v}", str(a))
    p2, l2 = frac_piece(str(c), str(a))
    return p1 + [("text", " = ")] + p2, f"{l1} = {l2}"


def line_root_power():
    v = random.choice("xxy")
    kind = random.choice(["sqrt_eq", "x=sqrt", "pm", "x2=", "pow", "cube"])
    n = random.choice([4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144])
    r = int(math.isqrt(n))
    if kind == "sqrt_eq":
        return [("sqrt", str(n)), ("text", f" = {r}")], f"sqrt({n}) = {r}"
    if kind == "x=sqrt":
        return [("text", f"{v} = "), ("sqrt", str(n))], f"{v} = sqrt({n})"
    if kind == "pm":
        return [("text", f"{v} = "), ("pm",), ("text", f"{r}")], f"{v} = +-{r}"
    if kind == "x2=":
        return [("text", v), ("sup", "2"), ("text", f" = {n}")], f"{v}^2 = {n}"
    if kind == "pow":
        b, e = rint(2, 9), rint(2, 4)
        return [("text", str(b)), ("sup", str(e)), ("text", f" = {b ** e}")], f"{b}^{e} = {b ** e}"
    cube = rint(2, 9) ** 3
    return [("text", f"{v}"), ("sup", "3"), ("text", f" = {cube}")], f"{v}^3 = {cube}"


def line_arith():
    a, b = rint(2, 99), rint(2, 99)
    op = random.choice(["+", "-", "*", "*", "/"])
    if op == "/":
        b = rint(2, 12); a = b * rint(2, 12)
        return [("text", f"{a} ÷ {b} = {a // b}")] if random.random() < 0.5 else [("text", f"{a}/{b} = {a // b}")], f"{a} / {b} = {a // b}"
    val = {"+": a + b, "-": a - b, "*": a * b}[op]
    shown = {"+": "+", "-": "-", "*": random.choice(["×", "·", "x"])}[op]
    return [("text", f"{a} {shown} {b} = {val}")], f"{a} {op} {b} = {val}"


def line_bindings():
    return [("text", f"a = {rint(1, 5)}, b = {rint(-9, 9, True)}, c = {rint(-9, 9, True)}")], None   # label filled below


def line_annotation():
    op, n = random.choice(["-", "+", "/"]), rint(1, 12)
    gap = " " * rint(4, 9)
    return [("text", f"{op}{n}{gap}{op}{n}")], f"{op} {n} {op} {n}"


def line_inequality():
    v = random.choice(VARS)
    a, b, c = rint(2, 9), rint(1, 9), rint(2, 30)
    sym = random.choice([">", "<", ">=", "<="])
    shown = {">=": "≥", "<=": "≤"}.get(sym, sym)
    if random.random() < 0.5:
        return [("text", f"{a}{v} + {b} {shown} {c}")], f"{a}{v} + {b} {sym} {c}"
    return [("text", f"{v} {shown} {c}")], f"{v} {sym} {c}"


GENERATORS = [(line_linear, 30), (line_distribute, 8), (line_quadratic, 12), (line_fraction, 14),
              (line_root_power, 12), (line_arith, 10), (line_bindings, 4), (line_annotation, 5), (line_inequality, 5)]


def make_line():
    gen = random.choices([g for g, _ in GENERATORS], weights=[w for _, w in GENERATORS])[0]
    pieces, label = gen()
    if label is None:   # bindings: label is the text itself
        label = pieces[0][1]
    return pieces, tidy(label)

# ---------------------------------------------------------------- how to draw it


class Hand:
    """One writer: a font, a size, a slant, jitter amounts, a pen."""

    def __init__(self, fonts):
        self.font_path = random.choice(fonts)
        self.size = rint(40, 72)
        self.font = ImageFont.truetype(str(self.font_path), self.size)
        self.small = ImageFont.truetype(str(self.font_path), int(self.size * 0.62))
        self.symbol = ImageFont.truetype(SYMBOL_FONT, self.size)
        self.jitter = random.uniform(0.5, 3.5)       # px
        self.rot = random.uniform(0, 7)              # degrees per glyph
        self.shear = random.uniform(-0.28, 0.28)
        self.weight = random.choice([0, 0, 1, 1, 2])
        self.ink = random.choice([(10, 10, 10), (20, 20, 40), (25, 35, 110), (40, 40, 40), (70, 70, 70), (15, 60, 30)])
        self.alpha = rint(190, 255) if self.ink[0] < 60 else rint(140, 230)   # pencil is lighter

    def glyph(self, ch, small=False):
        font = self.small if small else self.font
        if ch in "√±×÷≥≤·":
            font = ImageFont.truetype(SYMBOL_FONT, int(self.size * (0.62 if small else 1.0)))
        try:
            box = font.getbbox(ch, anchor="ls")   # relative to the baseline: box[1] is negative above it
        except Exception:
            box = (0, -self.size, self.size // 2, 0)
        w, h = max(1, box[2] - box[0] + 6), max(1, box[3] - box[1] + 6)
        layer = Image.new("L", (w, h), 0)
        ImageDraw.Draw(layer).text((3 - box[0], 3 - box[1]), ch, font=font, fill=255, anchor="ls")
        if self.rot:
            layer = layer.rotate(random.uniform(-self.rot, self.rot), resample=Image.BICUBIC, expand=True)
        return layer, box, (font.getlength(ch) if ch != " " else self.size * 0.3)


def paste_ink(canvas, layer, x, y, hand):
    """Stamp a glyph mask onto the ink canvas (an L image: 255 = ink)."""
    canvas.paste(Image.new("L", layer.size, 255), (int(x), int(y)), layer)


def render_pieces(pieces, hand):
    """Lay the pieces out on a wide ink mask; returns the cropped mask."""
    W, H = 2200, 420
    ink = Image.new("L", (W, H), 0)
    x, base = 40, 240   # baseline y
    for piece in pieces:
        kind = piece[0]
        if kind == "text":
            x = draw_run(ink, piece[1], x, base, hand)
        elif kind == "sup":
            x = draw_run(ink, piece[1], x + 2, base - int(hand.size * 0.45), hand, small=True) + 2
        elif kind == "sqrt":
            x = draw_sqrt(ink, piece[1], x, base, hand)
        elif kind == "pm":
            x = draw_run(ink, "±", x, base, hand)
        elif kind == "frac":
            x = draw_frac(ink, piece[1], piece[2], x, base, hand)
        elif kind == "frac_sqrt":   # quadratic formula: (-b ± √inner) / den
            x = draw_frac(ink, None, piece[3], x, base, hand, numerator_fn=lambda img, x0, y0: draw_sqrt(img, piece[2], draw_run(img, piece[1] + "± ", x0, y0, hand), y0, hand))
    return ink


def draw_run(ink, text, x, y, hand, small=False):
    raised = False   # after "^": draw the exponent small and raised, the caret itself is not written
    for ch in text:
        if ch == "^":
            raised = True
            continue
        if raised and not ch.isdigit():
            raised = False
        if raised:
            layer, box, adv = hand.glyph(ch, True)
            paste_ink(ink, layer, x + 2 + box[0] - 3, y - int(hand.size * 0.45) + box[1] - 3, hand)
            x += adv * 1.05 + 2
            continue
        layer, box, adv = hand.glyph(ch, small)
        if ch != " ":
            dx, dy = random.uniform(-hand.jitter, hand.jitter), random.uniform(-hand.jitter, hand.jitter)
            paste_ink(ink, layer, x + box[0] - 3 + dx, y + box[1] - 3 + dy, hand)   # sits on the baseline
        x += adv * random.uniform(0.92, 1.12) + (2 if small else 3)
    return x


def draw_sqrt(ink, inner, x, y, hand):
    """A radical sign with its bar over the radicand."""
    size = hand.size
    d = ImageDraw.Draw(ink)
    x0, x1, x2 = x, x + size * 0.28, x + size * 0.5
    d.line([(x0, y - size * 0.35), (x1, y + size * 0.05), (x2, y - size * 0.95)], fill=255, width=max(2, size // 14))
    end = draw_run(ink, inner, x2 + 4, y, hand)
    d.line([(x2, y - size * 0.95), (end + 2, y - size * 0.95)], fill=255, width=max(2, size // 16))
    return end + 6


def draw_frac(ink, num, den, x, y, hand, numerator_fn=None):
    """Numerator over a bar over the denominator, centred on the bar."""
    size = hand.size
    top_y, bot_y = y - int(size * 0.55), y + int(size * 0.75)
    start = x + 6
    if numerator_fn:
        end_n = numerator_fn(ink, start, top_y)
    else:
        end_n = draw_run(ink, num, start, top_y, hand)
    end_d = draw_run(ink, den, start + max(0, (end_n - start) // 2 - len(den) * size // 4), bot_y, hand)
    end = max(end_n, end_d) + 6
    ImageDraw.Draw(ink).line([(x, y - size * 0.12), (end, y - size * 0.12)], fill=255, width=max(2, size // 14))
    return end + 8


def paper(size, kind):
    w, h = size
    base = random.choice([(255, 255, 255), (250, 248, 240), (246, 244, 236), (252, 252, 250)])
    img = Image.new("RGB", size, base)
    d = ImageDraw.Draw(img)
    if kind == "lined":
        gap = rint(44, 70)
        for yy in range(rint(0, gap), h, gap):
            d.line([(0, yy), (w, yy)], fill=(170, 190, 225), width=1)
    elif kind == "grid":
        gap = rint(26, 40)
        for yy in range(0, h, gap):
            d.line([(0, yy), (w, yy)], fill=(200, 210, 230), width=1)
        for xx in range(0, w, gap):
            d.line([(xx, 0), (xx, h)], fill=(200, 210, 230), width=1)
    return img


def rough_up(ink, hand):
    """Shear, thicken, put on paper, light, blur, tilt, noise, like a phone photo of a page."""
    box = ink.getbbox()
    if not box:
        return None
    ink = ink.crop((max(0, box[0] - 30), max(0, box[1] - 24), box[2] + 30, box[3] + 24))
    if hand.shear:
        w, h = ink.size
        ink = ink.transform((w + int(abs(hand.shear) * h), h), Image.AFFINE, (1, hand.shear, -hand.shear * h if hand.shear > 0 else 0, 0, 1, 0), resample=Image.BICUBIC)
    if hand.weight:
        ink = ink.filter(ImageFilter.MaxFilter(2 * hand.weight + 1))
    ink = ink.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.1)))
    page = paper(ink.size, random.choices(["plain", "lined", "grid"], weights=[5, 3, 2])[0])
    colour = Image.new("RGB", ink.size, hand.ink)
    mask = ink.point(lambda p: int(p * hand.alpha / 255))
    page.paste(colour, (0, 0), mask)
    # uneven light: a soft gradient, sometimes a shadow blob
    w, h = page.size
    if random.random() < 0.7:
        big = max(w, h) * 2
        light = Image.linear_gradient("L").resize((big, big)).rotate(random.uniform(0, 360), expand=False)
        light = light.crop(((big - w) // 2, (big - h) // 2, (big - w) // 2 + w, (big - h) // 2 + h))   # the centre: no corners
        dark = random.uniform(0.05, 0.35)
        light = light.point(lambda p: 255 - int(p * dark))
        page = Image.composite(page, Image.new("RGB", page.size, (0, 0, 0)), light)
    page = page.rotate(random.uniform(-4, 4), resample=Image.BICUBIC, expand=True, fillcolor=page.getpixel((2, 2)))
    if random.random() < 0.6:
        page = page.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.4)))
    # downscale to a phone-crop-like height
    target_h = rint(70, 170)
    page = page.resize((max(40, int(page.width * target_h / page.height)), target_h), Image.LANCZOS)
    if random.random() < 0.5:   # sensor noise
        noise = Image.effect_noise(page.size, rint(4, 18)).convert("RGB")
        page = Image.blend(page, noise, random.uniform(0.03, 0.12))
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", default=None, help="also write a contact sheet of the first 40 lines")
    args = ap.parse_args()
    random.seed(args.seed)
    fonts = sorted(FONT_DIR.glob("*.ttf"))
    assert fonts, f"no fonts in {FONT_DIR}; run the font download first"
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, sheet = [], []
    i = 0
    while len(rows) < args.n:
        hand = Hand(fonts)
        pieces, label = make_line()
        try:
            img = rough_up(render_pieces(pieces, hand), hand)
        except Exception as exc:   # a font missing a glyph, an odd layout: skip the line
            continue
        if img is None:
            continue
        path = out / f"{args.seed}_{i:06d}.jpg"
        img.save(path, quality=rint(55, 95))
        rows.append({"image": str(path.relative_to(HERE)), "text": label, "source": "synth", "font": hand.font_path.stem})
        if args.sheet and len(sheet) < 40:
            sheet.append((img, label))
        i += 1
        if len(rows) % 2000 == 0:
            print(f"  {len(rows)}/{args.n}", flush=True)
    jsonl = out.with_suffix(".jsonl")
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} lines -> {jsonl.relative_to(HERE)} ({out.relative_to(HERE)}/)")
    if args.sheet:
        cols, cw, ch = 2, 640, 150
        board = Image.new("RGB", (cols * cw, math.ceil(len(sheet) / cols) * ch), "white")
        d = ImageDraw.Draw(board)
        for k, (img, label) in enumerate(sheet):
            x, y = (k % cols) * cw, (k // cols) * ch
            thumb = img.copy(); thumb.thumbnail((cw - 10, ch - 28))
            board.paste(thumb, (x + 5, y + 4))
            d.text((x + 5, y + ch - 20), label, fill=(120, 0, 0))
        board.save(args.sheet, quality=85)
        print("contact sheet:", args.sheet)


if __name__ == "__main__":
    main()
