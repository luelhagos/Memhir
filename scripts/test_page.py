"""Page behaviour tests in headless Chrome, with the model stubbed (no quota used).

Checks:
  - "Let's do it together" is disabled until the student has had two hints on
    the current error, and opens on an explicit request ("show me the solution").
  - A low-confidence error (SymPy could not check it) is never buzzed or spoken.
  - A confirmed error is buzzed, then spoken after the "not what I wrote" window.

Needs google-chrome on the PATH and the server running (default http://127.0.0.1:8000).
Usage:  python scripts/test_page.py [base_url]
"""

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
PHOTO = next(p for p in (ROOT / "test_images" / "test2_f.jpeg", ROOT / "test_images" / "typed" / "typed_02.png") if p.exists())
PORT = 9339


def model_line(i, text, verdict, confidence="high", sympy="follows"):
    return {"index": i, "text": text, "verdict": verdict, "model_verdict": verdict, "reason": "r",
            "hint": "hint " + text, "hint2": "second hint " + text, "mistake": "sign",
            "bbox": [100 + i * 110, 80, 180 + i * 110, 700], "confidence": confidence, "sympy": sympy}


PROBLEM = model_line(0, "2x + 6 = 10", "correct", "high", "unchecked")
CHECKS = [
    [PROBLEM, model_line(1, "2x = 10 + 6", "error", "low", "unchecked")],   # 1 unparseable: silent
    [PROBLEM, model_line(1, "2x = 10 + 6", "error")],                       # 2 confirmed: hint 1
    [PROBLEM, model_line(1, "2x = 16", "error")],                           # 3 new wrong attempt: hint 2
]
STUB = """
window.__spoken = []; window.__buzz = 0; let n = 0;
speechSynthesis.speak = u => window.__spoken.push(u.text);
navigator.vibrate = () => { window.__buzz++; return true; };
const CHECKS = %s;
window.fetch = async (url, opts) => {
  const body = opts && opts.body ? JSON.parse(opts.body) : {};
  let data = {ok: true};
  if (url === '/check') data = {summary: 's', server_ms: 1, lines: CHECKS[Math.min(n++, CHECKS.length - 1)].map(l => ({...l}))};
  if (url === '/ask') data = {answer: 'tap the button'};
  return new Response(JSON.stringify(data), {status: 200, headers: {'Content-Type': 'application/json'}});
};
""" % json.dumps(CHECKS)


async def run(base_url: str) -> int:
    for _ in range(40):
        try:
            page = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")) if t["type"] == "page")
            break
        except Exception:
            time.sleep(0.25)
    failures = 0

    def check(name, ok):
        nonlocal failures
        failures += not ok
        print(("ok    " if ok else "FAIL  ") + name)

    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        n = 0

        async def cmd(method, **params):
            nonlocal n
            n += 1
            await ws.send(json.dumps({"id": n, "method": method, "params": params}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == n:
                    return msg.get("result", msg)

        async def js(expr):
            r = await cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
            return r.get("result", {}).get("value")

        async def idle():
            for _ in range(40):
                await asyncio.sleep(0.15)
                if not await js("busy || askBtn.disabled"):
                    return

        spoken = lambda: js("JSON.stringify(window.__spoken.splice(0))")
        await cmd("Page.enable")
        await cmd("Page.addScriptToEvaluateOnNewDocument", source=STUB)
        await cmd("Page.navigate", url=base_url + "/")
        await asyncio.sleep(2)
        doc = await cmd("DOM.getDocument")
        node = await cmd("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector="#file")
        await cmd("DOM.setFileInputFiles", files=[str(PHOTO)], nodeId=node["nodeId"])
        await asyncio.sleep(1)
        await idle()
        await asyncio.sleep(3.5)
        check("unparseable error: nothing spoken, no buzz", await spoken() == "[]" and await js("window.__buzz") == 0)
        check("together button starts disabled", await js("together.disabled"))
        await js("window.__flashed = false; new MutationObserver(() => { if (flash.classList.contains('on')) window.__flashed = true; }).observe(flash, {attributes: true})")
        await js("checkBtn.click()")
        await idle()
        buzzed = await js("window.__buzz")
        await asyncio.sleep(3.5)
        check("confirmed error: buzz, then first hint spoken", buzzed == 1 and "hint 2x = 10 + 6" in await spoken())
        check("confirmed error: red edge flash fired", await js("window.__flashed") is True)
        check("still disabled after one hint", await js("together.disabled"))
        await js("lastHintAt = Date.now() - 46000")   # the 45 s cool-down between hints on one line has passed
        await js("checkBtn.click()")
        await idle()
        await asyncio.sleep(3.5)
        check("second hint spoken on a new wrong attempt", "second hint" in await spoken())
        check("enabled after two hints", not await js("together.disabled"))
        await js("startProblem('fresh')")
        check("new problem: disabled again", await js("together.disabled"))
        # the Hint button: escalates only when the wrong line changed; never twice for the same text
        await js("startProblem('fresh'); lastLines = fullLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 + 6", "error")) + "]")
        await js("hint.click()")
        first = await spoken()
        await js("hint.click()")
        again = await spoken()
        check("hint button: first tap gives the hint", "hint 2x = 10 + 6" in first)
        check("hint button: second tap without a change repeats it", "Same hint as before" in again and "second hint" not in again)
        check("together still disabled after a repeated hint", await js("together.disabled"))
        await js("lastLines = fullLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 4", "error")) + "]")
        await js("hint.click()")
        check("hint button: escalates after the line changed", "second hint" in await spoken())
        check("together opens after two real attempts", not await js("together.disabled"))
        await js("startProblem('fresh'); lastLines = fullLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 + 6", "error", "low", "unchecked")) + "]")
        await js("hint.click()")
        check("unverified page: hint is given with a caveat", "I may be misreading" in await spoken())
        await js("startProblem('fresh'); lastLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 4", "correct")) + "]; updateTogetherGate()")
        check("whole page correct: opens as a recap", not await js("together.disabled") and await js("together.textContent") == "Review it together")
        await js("lastLines = [" + json.dumps(model_line(0, "old", "unclear", "low", "unchecked")) + ", " + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 4", "correct")) + "]; updateTogetherGate()")
        check("crossed-out lines do not block the recap", not await js("together.disabled"))
        await js("question.value = 'can you show me the solution?'; askForm.requestSubmit()")
        await idle()
        check("explicit request opens it", not await js("together.disabled"))
        # policy "only when I ask": the cue still fires, nothing is spoken automatically
        await spoken()   # drain the spoken answer to that question
        await js("policy.value = 'ask'; startProblem('again'); window.__buzz = 0")
        await js("speakAbout([" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 99", "error")) + "])")
        await asyncio.sleep(3.5)
        buzz, said = await js("window.__buzz"), await spoken()
        check(f"only-when-I-ask: cue fires, no speech (buzz={buzz}, spoken={said}, policy={await js('policySelect.value')})", buzz == 1 and said == "[]")
        # cue preferences: with Buzz unticked, a mistake must not vibrate
        await js("buzz.checked = false; window.__buzz = 0; startProblem('third')")
        await js("speakAbout([" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 77", "error")) + "])")
        check("buzz unticked: no vibration on a mistake", await js("window.__buzz") == 0)
        # a superseded (fixed) mistake is quiet: no hint, and the recap opens
        fixed = dict(model_line(1, "2x = 10 + 6", "error"), superseded=True)
        await js("buzz.checked = true; window.__buzz = 0; startProblem('fourth'); lastLines = fullLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(fixed) + ", " + json.dumps(model_line(2, "2x = 4", "correct")) + "]; updateTogetherGate()")
        await js("speakAbout(lastLines)")
        await asyncio.sleep(3.5)
        check("superseded mistake: no buzz, nothing spoken", await js("window.__buzz") == 0 and await spoken() == "[]")
        check("superseded mistake: recap opens", not await js("together.disabled"))
        # crossing out the erroneous line: highlight gone, 'fixed' banner shown, escalation cleared
        await js("startProblem('fifth'); window.__buzz = 0")
        await js("speakAbout([" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 + 6", "error")) + "])")
        await asyncio.sleep(3.5); await spoken()
        crossed = dict(model_line(1, "2x = 10 + 6", "error"), crossed_out=True, reason="Crossed out: sign slip")
        await js("lastLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(crossed) + ", " + json.dumps(model_line(2, "2x = 4", "correct")) + "]; drawBoxes(lastLines); showResults(lastLines); speakAbout(lastLines)")
        await asyncio.sleep(0.5)
        check("crossed-out error: no highlight on the frame", await js("labels.children.length") == 0)
        check("crossed-out error: 'fixed' banner replaces the hint", await js("said.textContent") == "That fixed it. Nice work.")
        check("crossed-out error: escalation level cleared", await js("hintLevel") == 0 and await js("errorIndex") == -1)
        check("crossed-out line keeps its verdict in the list", "error (crossed out)" in await js("results.children[1].textContent"))
        # rewriting the wrong line in place (the usual fix): the hint caption is replaced too
        await js("policy.value = 'now'; startProblem('sixth'); window.__buzz = 0; said.hidden = true; said.textContent = ''")
        await js("speakAbout([" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 + 7", "error")) + "])")
        await asyncio.sleep(4); await spoken()
        check(f"rewritten line: hint caption shown first ({await js('said.textContent')!r})", not await js("said.hidden") and "fixed it" not in await js("said.textContent"))
        await js("lastLines = [" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 - 6", "correct")) + "]; speakAbout(lastLines)")
        check("rewritten line: 'fixed' banner replaces the hint", await js("said.textContent") == "That fixed it. Nice work.")
        # a new page with no trace of the old mistake: the stale caption is hidden
        await js("startProblem('seventh')")
        await js("speakAbout([" + json.dumps(PROBLEM) + ", " + json.dumps(model_line(1, "2x = 10 + 8", "error")) + "])")
        await asyncio.sleep(4); await spoken()
        await js("speakAbout([" + json.dumps(dict(PROBLEM, text="5y + 1 = 11")) + ", " + json.dumps(model_line(1, "5y = 10", "correct")) + "])")
        check("new page: stale hint caption hidden", await js("said.hidden"))
        # language first: labels follow the selector (Spanish), and back
        await js("lang.value = 'es'; lang.dispatchEvent(new Event('change'))")
        check("Spanish labels applied", await js("start.textContent") == "Iniciar sesión" and (await js("voice.textContent")).startswith("Voz") and await js("mode.options[1].textContent") == "Solo la respuesta final")
        await js("lang.value = 'en'; lang.dispatchEvent(new Event('change'))")
        check("English labels restored", await js("start.textContent") == "Start session")
        # "I'm done" by voice: short done-phrases trigger a check; a real question does not
        check("saysDone: phrases", await js("[saysDone(\"I'm done\"), saysDone('check my answer'), saysDone('ya terminé'), saysDone('listo'), saysDone('why is the sign wrong on line two'), saysDone('I am done with this, what is the answer to the next one')]") == [True, True, True, True, False, False])
        # final-answer mode: a right answer gets the success cue (green flash + short buzz)
        await js("mode.value = 'final'; switchMode(); window.__buzz = 0; lastFinalKey = ''")
        await js("speakAboutFinal([" + json.dumps(model_line(0, "x = 2", "correct")) + "])")
        check("final right: success cue (buzz + green flash)", await js("window.__buzz") == 1 and await js("flash.classList.contains('good')"))
        check("final right: spoken in the language", await js("said.textContent") == "Your final answer is right.")
        await js("mode.value = 'step'; switchMode()")
        check("raw response hidden without ?debug", await js("rawBox.hidden"))
        # review intro: what went right and where it slipped, before step 1
        intro = await js("recapOfWork([" + json.dumps(PROBLEM) + ", " + json.dumps(crossed) + ", " + json.dumps(model_line(2, "2x = 4", "correct")) + "])")
        check("review opens with the student's own work", intro.startswith("Here is what you did") and "Line 2 slipped" in intro and "fixed it" in intro)
        # End session silences a walkthrough in progress
        await js("walk.hidden = false; speechSynthesis.speaking = true; window.__cancelled = 0; speechSynthesis.cancel = () => window.__cancelled++; end.click()")
        check("End session stops speech and closes the walkthrough", await js("window.__cancelled") >= 1 and await js("walk.hidden"))
        # Clear during a check in flight: the late result must not speak or draw
        await js("speechSynthesis.speaking = false; window.__spoken = []; busy = false; window.__slow = true; const origFetch = window.fetch; window.fetch = async (u, o) => { if (u === '/check') await new Promise(r => setTimeout(r, 1200)); return origFetch(u, o); }")
        await js("checkBtn.click()")
        await asyncio.sleep(0.3)
        await js("document.getElementById('clear').click()")
        await idle(); await asyncio.sleep(4)
        check("Clear during a check: nothing spoken, nothing listed", await spoken() == "[]" and await js("results.children.length") == 0)
    print(f"{'all good' if not failures else str(failures) + ' failure(s)'}")
    return 1 if failures else 0


def main() -> int:
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        print("No Chrome found; skipping page tests.")
        return 0
    base_url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    with tempfile.TemporaryDirectory() as profile:
        proc = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
                                 "--no-first-run", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            return asyncio.run(run(base_url))
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
