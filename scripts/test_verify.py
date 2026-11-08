"""Check the SymPy second opinion on its own: no server, no model, no network.

Usage:  python scripts/test_verify.py           # offline checks
        python scripts/test_verify.py --live    # also one model call per language on a fixed
                                                # image, to check the Tigrinya hint path
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import clean_result, follows, parse_line  # noqa: E402

# (line above, this line, expected): True = follows, False = breaks, None = cannot check
CASES = [
    ("3x + 5 = 20", "3x = 15", True),
    ("3x + 5 = 20", "3x = 25", False),
    ("3x = 25", "x = 25/3", True),
    ("2x + 6 = 10", "2x = 10 + (-6)", True),
    ("2x = 10 + (-6)", "2x = 10 + 6", False),
    ("x = 16/2", "x = 8", True),
    ("4(x - 3) = 20", "4x - 12 = 20", True),
    ("4(x - 3) = 20", "4x - 3 = 20", False),
    ("-3(x - 4) = 18", "-3x + 12 = 18", True),
    ("-3x = 6", "x = 2", False),
    ("-3x = 6", "x = -2", True),
    ("x/3 + 2 = 5", "x + 6 = 15", True),
    ("x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0", True),
    ("(x + 3)^2 = 25", "x^2 + 9 = 25", False),
    ("0.5x + 1.5 = 4", "0.5x = 2.5", True),
    ("3/4 x = 9", "x = 12", True),
    ("x = 25/3", "x = 8.33", False),
    ("x² = 16", "x^2 - 16 = 0", True),
    ("3x = 15", "x = 15 ÷ 3", True),
    ("x − 4 = 1", "x = 5", True),
    ("x^2 = 4", "x = 2", False),
    ("sqrt(x) = 3", "x = 9", True),
    ("y = 2x + 3", "y - 3 = 2x", True),
    ("y = 2x + 3", "y - 3 = 3x", None),          # several unknowns: only "same equation" is asserted
    ("20 - 5 = 15", "15 / 3 = 5", True),
    ("3x = 15", "20 - 5 = 16", False),
    ("2(x + 3)", "2x + 6", True),
    ("2(x + 3)", "2x + 3", False),
    ("x = 5", "2x + 6", None),                   # equation vs expression
    ("∫ x^2 dx = x^3/3 + C", "∫ x^2 dx = x^3/3 + C", None),
    ("Problem 3: Find the area.", "x = 5", None),
    ("b = 2y = 4π^2", "b = 3", None),            # two "=" in one line
    ("x = 2, x = 3", "x = 2", None),
    ("Find x", "x = 5", None),
    ("x = 9^9^9^9", "x = 1", None),              # refused: would take forever to evaluate
    ("__import__('os').system('id')", "x = 1", None),   # refused: not algebra
    ("", "x = 1", None),
    ("y = 2(x + 2)", "y = 2x + 4", True),          # what "= 2x + 4" becomes once the left side is carried
    ("y = 2(x + 2)", "y = 2x + 8", False),
]


# Whole results through the second opinion: (lines as the model returned them, expected final verdicts).
# A spoken hint needs verdict "error" with confidence "high", so an "unclear" here means no buzz, no speech.
def model(text, verdict, reason="r"):
    return {"text": text, "verdict": verdict, "reason": reason, "hint": "h", "hint2": "h2", "mistake": "sign", "bbox": [0, 0, 0, 0]}

RESULTS = [
    ("confirmed error is spoken", [model("3x + 5 = 20", "correct"), model("3x = 25", "error")], ["correct", "error"]),
    ("error SymPy disputes is softened", [model("3x = 15", "correct"), model("x = 5", "error")], ["correct", "unclear"]),
    ("error SymPy cannot check is softened", [model("∫ x dx = x^2/2 + C", "correct"), model("∫ x dx = x^2 + C", "error")], ["correct", "unclear"]),
    ("valid step after an error is consistent", [model("2x + 3 = 8", "correct"), model("2x = 8 + 3", "error"), model("2x = 11", "correct")], ["correct", "error", "consistent"]),
    ("left-hand side carried forward", [model("y = 2(x + 2)", "correct"), model("= 2x + 4", "correct"), model("= 2x + 8", "error")], ["correct", "correct", "error"]),
    ("crossed-out mistake is skipped as predecessor", [model("2x + 6 = 10", "correct"), model("2x = 10 + 6", "error", "Crossed out: sign slip"), model("2x = 10 - 6", "correct")],
     ["correct", "error", "correct"]),
    ("partial substitution is not an error", [model("2x^2 + 4x + 2 = 0", "correct"), model("a = 2, b = 4, c = 2", "correct"),
                                              model("x = (-b +- sqrt(b^2 - 4ac)) / (2a)", "correct"), model("x = (-4 +- sqrt(16 - 4(4))) / (2a)", "correct"),
                                              model("x = (-4 +- 0)/4", "correct"), model("x = -1", "correct")],
     ["correct", "correct", "correct", "correct", "correct", "correct"]),
    ("partial substitution the model calls an error is softened", [model("2x^2 + 4x + 2 = 0", "correct"), model("a = 2, b = 4, c = 2", "correct"),
                                              model("x = (-b +- sqrt(b^2 - 4ac)) / (2a)", "correct"), model("x = (-4 +- sqrt(16 - 4(4))) / (2a)", "error")],
     ["correct", "correct", "correct", "unclear"]),
    ("a wrong substituted value is an error", [model("2x^2 + 4x + 2 = 0", "correct"), model("a = 2, b = 4, c = 2", "correct"),
                                              model("x = (-b +- sqrt(b^2 - 4ac)) / (2a)", "correct"), model("x = (-4 +- sqrt(16 - 4(4))) / (2(4))", "error")],
     ["correct", "correct", "correct", "error"]),
    ("bindings reset at a new problem", [model("2x^2 + 4x + 2 = 0", "correct"), model("a = 2, b = 4, c = 2", "correct"), model("x = -1", "correct"),
                                         model("x^2 + 6x + 9 = 0", "correct", "New problem: second equation"), model("a = 1, b = 6, c = 9", "correct"),
                                         model("x = (-6 +- sqrt(36 - 4(9))) / (2a)", "correct")],
     ["correct", "correct", "correct", "correct", "correct", "correct"]),
    ("operation annotation line is not a predecessor (3x + 7 = 14, '-7 -7', 3x = 8)",
     [model("3x + 7 = 14", "correct"), model("- 7 - 7", "correct"), model("3x = 8", "error"), model("x = 8/3", "correct")],
     ["correct", "correct", "error", "consistent"]),
    ("annotation line, then a right step", [model("3x + 7 = 14", "correct"), model("- 7 - 7", "correct"), model("3x = 7", "correct"), model("x = 7/3", "correct")],
     ["correct", "correct", "correct", "correct"]),
    ("restart after a mistake", [model("3x + 5 = 10", "correct"), model("3x = 10 + 5", "error"), model("", "unclear"),
                                 model("3x = 10 - 5", "correct"), model("3x = 5", "correct"), model("x = 5/3", "correct")],
     ["correct", "error", "unclear", "correct", "correct", "correct"]),
]


def main() -> int:
    failures = 0
    for above, line, expected in CASES:
        got = follows(parse_line(above), parse_line(line))
        if got is not expected:
            failures += 1
            print(f"FAIL  {above!r} -> {line!r}: got {got}, expected {expected}")
    print(f"{len(CASES) - failures}/{len(CASES)} step pairs judged as expected")
    for name, lines, expected in RESULTS:
        got = [line["verdict"] for line in clean_result({"lines": lines})["lines"]]
        spoken = [line["text"] for line in clean_result({"lines": lines})["lines"]
                  if line["verdict"] == "error" and line["confidence"] == "high"]
        if got != expected:
            failures += 1
            print(f"FAIL  {name}: got {got}, expected {expected}")
        elif "softened" in name and spoken:
            failures += 1
            print(f"FAIL  {name}: would be spoken: {spoken}")
        elif name == "partial substitution is not an error":
            out = clean_result({"lines": lines})["lines"]
            if not all(l["sympy"] == "follows" and l["confidence"] == "high" for l in out[3:]):
                failures += 1
                print(f"FAIL  {name}: lines 4-6 not verified: {[(l['sympy'], l['confidence']) for l in out[3:]]}")
        elif name == "a wrong substituted value is an error":
            out = clean_result({"lines": lines})["lines"]
            if not (out[3]["sympy"] == "breaks" and out[3]["confidence"] == "high"):
                failures += 1
                print(f"FAIL  {name}: line 4 is {out[3]['sympy']} / {out[3]['confidence']}, expected a verified error")
        elif name == "bindings reset at a new problem":
            out = clean_result({"lines": lines})["lines"]
            if not (out[5]["sympy"] == "follows" and out[5]["confidence"] == "high"):
                failures += 1
                print(f"FAIL  {name}: old bindings reused? last line is {out[5]['sympy']} / {out[5]['confidence']}")
        elif "crossed-out" in name:
            crossed, after = clean_result({"lines": lines})["lines"][1:3]
            if not (crossed["crossed_out"] and after["sympy"] == "follows" and after["confidence"] == "high"):
                failures += 1
                print(f"FAIL  {name}: crossed_out={crossed['crossed_out']} next sympy={after['sympy']} confidence={after['confidence']}")
        elif "restart" in name and not clean_result({"lines": lines})["lines"][1]["superseded"]:
            failures += 1
            print(f"FAIL  {name}: the superseded mistake was not marked")
    print(f"{len(RESULTS)} whole-result cases checked")
    if "--live" in sys.argv:
        failures += live_hint_language_check()
    return 1 if failures else 0


def live_hint_language_check() -> int:
    """hint_lang="ti" must leave the judgement unchanged and add non-empty Ethiopic hints."""
    import base64
    from google.genai import types
    from main import CHECK_PROMPT, clean_result, generate_with_fallback, prompt_for, schema_for
    jpeg = base64.b64decode(base64.b64encode((Path(__file__).resolve().parent.parent / "test_images" / "typed" / "typed_02.png").read_bytes()))
    image = types.Part.from_bytes(data=jpeg, mime_type="image/png")
    import time
    from fastapi import HTTPException
    results = {}
    for lang in ("en", "ti"):
        for attempt in range(3):
            try:
                raw = generate_with_fallback([image, prompt_for(CHECK_PROMPT, lang)], schema_for(lang))
                results[lang] = clean_result(raw, hint_lang=lang)
                break
            except HTTPException as exc:
                print(f"      live: {lang} attempt {attempt + 1} refused by the API ({str(exc.detail)[:60]})")
                time.sleep(10)
        else:
            print("SKIP  live: the model API is unavailable; run again later")
            return 0
    verdicts = {lang: [line["verdict"] for line in r["lines"]] for lang, r in results.items()}
    errors = [line for line in results["ti"]["lines"] if line["verdict"] == "error"]
    ethiopic = lambda text: any("\u1200" <= ch <= "\u137f" for ch in text)
    checks = [
        ("verdicts identical for en and ti", verdicts["en"] == verdicts["ti"]),
        ("an error line was found", bool(errors)),
        ("English hint present", all(line["hint"] for line in errors)),
        ("Tigrinya hint non-empty and in Ge'ez script", all(line.get("hint_ti") and ethiopic(line["hint_ti"]) for line in errors)),
    ]
    bad = 0
    for name, ok in checks:
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + "live: " + name)
    if errors:
        print("      en:", errors[0]["hint"]); print("      ti:", errors[0].get("hint_ti"))
    print("      verdicts:", verdicts)
    return bad


if __name__ == "__main__":
    sys.exit(main())
