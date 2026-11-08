"""Teacher view end to end: a server on a spare port, three simulated desks
(real /check on labelled pages: a few Gemini calls), then GET /class and /teacher.

    python scripts/test_teacher.py
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.headers, r.read()


def main():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MEMHIR_SOURCE="browser", MEMHIR_RTSP_URL="", MEMHIR_READER_URL="", TEACHIFY_UI="1", ACCESS_TOKEN="", DEMO_TOKEN="")
    # default (flag off): the classroom API and node page are absent, /teacher is the plain class view
    off = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT,
                           env=dict(env, TEACHIFY_UI="0"))
    try:
        for _ in range(60):
            try:
                get(base + "/healthz"); break
            except Exception:
                time.sleep(0.5)
        codes = {}
        for path in ("/api/state", "/node", "/static/teachify/style.css"):
            try:
                codes[path] = get(base + path)[0]
            except urllib.error.HTTPError as exc:
                codes[path] = exc.code
        check(all(c == 404 for c in codes.values()), f"TEACHIFY_UI off: classroom API and node page absent {codes}")
        check(b"api/state" not in get(base + "/teacher")[2] and json.loads(get(base + "/source")[2])["teachify"] is False, "TEACHIFY_UI off: plain /teacher, /source says teachify=false")
    finally:
        off.terminate(); off.wait()
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    try:
        for _ in range(60):
            try:
                get(base + "/healthz"); break
            except Exception:
                time.sleep(0.5)
        urllib.request.urlopen(urllib.request.Request(base + "/class/reset", method="POST")).read()
        status, _, page = get(base + "/teacher")
        check(status == 200 and b"Live class" in page and b"/api/state" in page, "/teacher serves the page")
        data = json.loads(get(base + "/class")[2])
        check(data["desks"] == [] and data["unresolved"] == 0, "empty class after reset")
        r = subprocess.run([sys.executable, "scripts/simulate_class.py", "--server", base, "--desks", "3", "--pause", "0.5", "--seed", "1"], cwd=ROOT, capture_output=True, text=True)
        print("       " + r.stdout.strip().replace("\n", "\n       "))
        data = json.loads(get(base + "/class")[2])
        check(len(data["desks"]) == 3 and {d["desk"] for d in data["desks"]} == {"2", "3", "4"}, f"three desks reported: {[d['desk'] for d in data['desks']]}")
        statuses = {d["desk"]: d["status"] for d in data["desks"]}
        check(all(s in ("fine", "error", "unclear") for s in statuses.values()), f"desk statuses: {statuses}")
        errs = [d for d in data["desks"] if d["status"] == "error"]
        check(all(d["error_line"] and d["error_text"] and d["error_since"] for d in errs), f"{len(errs)} desk(s) with an unresolved error carry line, text and since")
        check(data["unresolved"] == len(errs), "unresolved count matches")
        hm = data["heatmap"]
        check(hm["checks"] == 3 and (bool(hm["problems"]) == bool(errs)), f"heatmap from the verdict log: {hm['checks']} checks, {len(hm['problems'])} problem rows, kinds {hm['kinds']}")
        check(not any("image" in d for d in data["desks"]), "no frames in /class")
        if errs:
            desk = errs[0]["desk"]
            subprocess.run([sys.executable, "scripts/simulate_class.py", "--server", base, "--fix", desk], cwd=ROOT, capture_output=True, text=True)
            after = {d["desk"]: d["status"] for d in json.loads(get(base + "/class")[2])["desks"]}
            check(after[desk] != "error", f"desk {desk} resolves after a clean page ({after[desk]})")
        latest = json.loads(get(base + "/latest?desk=2")[2])
        check(latest.get("desk") == "2" and latest.get("result"), "/latest?desk=2 gives that desk's last check for the laptop screen")
        # the classroom layer (Teachify-compatible API): alerts, desk lights, the stream
        snap = json.loads(get(base + "/api/state")[2])
        open_alerts = [a for a in snap["alerts"] if a["status"] != "resolved"]
        check(len(open_alerts) == len(errs) - 1 and all(a["rows"] and a["brief"]["say"] for a in open_alerts), f"{len(open_alerts)} open alert(s) with rows and a brief (one resolved by the clean page)")
        resolved = [a for a in snap["alerts"] if a["status"] == "resolved"]
        check(resolved and resolved[0].get("resolved_by") == "student" and snap["self_corrected"] == 1, "a desk's own clean page resolves its alert and counts as fixed by the student")
        check(resolved and resolved[0].get("resolved_at") and snap.get("median_fix_s") is not None and snap["median_fix_s"] >= 0, f"time to fix recorded (median {snap.get('median_fix_s')})")
        if open_alerts:
            a = open_alerts[0]
            def post(path, body=None):
                req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}, method="POST")
                return json.load(urllib.request.urlopen(req))
            post(f"/api/alert/{a['id']}/ack")
            snap = json.loads(get(base + "/api/state")[2])
            led = json.loads(get(base + f"/api/device/desk-{int(a['desk']):02d}")[2])["led"]
            check(next(x for x in snap["alerts"] if x["id"] == a["id"])["status"] == "coming" and led == "coming", "On my way: alert 'coming', desk light 'coming'")
            post(f"/api/alert/{a['id']}/feedback", {"helpful": True})
            post(f"/api/alert/{a['id']}/resolve")
            snap = json.loads(get(base + "/api/state")[2])
            x = next(x for x in snap["alerts"] if x["id"] == a["id"])
            led = json.loads(get(base + f"/api/device/desk-{int(a['desk']):02d}")[2])["led"]
            check(x["status"] == "resolved" and x["feedback"] is True and led == "resolved", "Resolved + Helpful recorded; desk light green")
            r = post("/api/device/desk-03/press", {"source": "virtual"})
            snap = json.loads(get(base + "/api/state")[2])
            help_alert = next((x for x in snap["alerts"] if x["desk"] == "3" and x["help_requested"] and x["status"] != "resolved"), None)
            check(help_alert is not None and r["led"] in ("waiting", "coming"), "I'm stuck on desk 3: help alert opened, light amber")
            r = post("/api/device/desk-03/press", {"source": "hardware"})
            snap = json.loads(get(base + "/api/state")[2])
            check(snap["devices"]["desk-03"]["hardware_online"] and snap["devices"]["desk-03"]["last_source"] == "hardware", "hardware button press marks the node online")
        import socket as _s
        with urllib.request.urlopen(base + "/api/stream", timeout=10) as stream:
            first = stream.readline().decode()
        check(first.startswith("data: ") and "alerts" in first, "/api/stream sends a snapshot on connect")
        log = ROOT / "logs" / "verdicts.jsonl"
        check(log.exists() and sum(1 for _ in open(log)) >= 3, "verdict log written")
        # the same slip seen on two consecutive checks counts once in the heatmap
        import base64 as _b64
        page = (ROOT / "test_images" / "typed" / "typed_02.png").read_bytes()
        for _ in range(2):
            body = json.dumps({"image": _b64.b64encode(page).decode(), "desk": "9"}).encode()
            urllib.request.urlopen(urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json"}), timeout=120).read()
        hm = json.loads(get(base + "/class")[2])["heatmap"]
        row = next((r for r in hm["problems"] if r["problem"].replace(" ", "") == "2x+6=10"), None)
        check(row is not None and hm["per_desk"].get("9") == 1 and sum(row["counts"].values()) >= 1, f"same slip on two checks counts once (desk 9: {hm['per_desk'].get('9')})")
        # exports for the teacher
        status, headers, body = get(base + "/api/export/lesson.csv")
        head = body.decode().splitlines()[0] if body else ""
        check(status == 200 and "text/csv" in headers.get("Content-Type", "") and head.startswith("time,desk,problem,error_line"), f"lesson CSV: {head[:60]}")
        status, headers, body = get(base + "/api/export/reteach.csv")
        check(status == 200 and body.decode().startswith("problem,mistake,label,desks,reteach"), "reteach CSV")
        js = json.loads(get(base + "/api/export/lesson.json")[2])
        check({"slips", "reteach", "desks", "median_fix_s"} <= set(js), "lesson JSON")
        # the page's Model selector: a closed model named per request is the one that answers
        body = json.dumps({"image": _b64.b64encode(page).decode(), "desk": "9", "model": "gemini-3.5-flash-lite", "reader": "off"}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json"}), timeout=120))
        check(r.get("model") == "gemini-3.5-flash-lite", f"model override honoured ({r.get('model')})")
        # the teacher's language: set once for the class; the next check carries the reason and hints in it
        post("/api/class/settings", {"lang": "es", "model": "gemini-3.5-flash-lite"})
        settings = json.loads(get(base + "/api/class/settings")[2])
        check(settings["lang"] == "es" and settings["model"] == "gemini-3.5-flash-lite", f"class settings stored: {settings['lang']}, {settings['model']}")
        body = json.dumps({"image": _b64.b64encode(page).decode(), "desk": "12"}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json"}), timeout=120))
        err = next((l for l in r["lines"] if l["verdict"] == "error"), None)
        check(r.get("model") == "gemini-3.5-flash-lite", f"class-wide model used ({r.get('model')})")
        check(err is not None and err.get("reason_es") and err.get("hint_es"), f"reason and hint in the teacher's language: {(err or {}).get('reason_es', '')[:50]!r}")
        snap = json.loads(get(base + "/api/state")[2])
        a12 = next((a for a in snap["alerts"] if a["desk"] == "12"), None)
        check(a12 is not None and a12["brief"].get("diagnosis_local") and a12["brief"].get("say_local"), "alert card carries the teacher-language texts")
        post("/api/class/settings", {"lang": "en", "model": ""})
        urllib.request.urlopen(urllib.request.Request(base + "/api/demo/reset", method="POST")).read()
        snap = json.loads(get(base + "/api/state")[2])
        check(not snap["students"] and not snap["alerts"] and snap["self_corrected"] == 0, "demo reset clears desks, alerts and counters")
    finally:
        srv.terminate(); srv.wait()
    # with DEMO_TOKEN set: reads open, actions need ?token=, the dashboard says it is read-only
    locked = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT,
                              env=dict(env, ACCESS_TOKEN="t3st"))
    try:
        for _ in range(60):
            try:
                get(base + "/health"); break
            except Exception:
                time.sleep(0.5)
        def code(path, method="POST"):
            try:
                return urllib.request.urlopen(urllib.request.Request(base + path, data=b"{}" if method == "POST" else None,
                                              headers={"Content-Type": "application/json"}, method=method)).status
            except urllib.error.HTTPError as exc:
                return exc.code
        check(code("/api/state", "GET") == 200 and json.loads(get(base + "/api/state")[2]).get("token_required") is True, "token set: reads open, snapshot says token_required")
        check(code("/api/demo/reset") == 403 and code("/class/reset") == 403 and code("/api/class/settings") == 403, "token set: reset, old reset and settings refused without it")
        check(code("/api/demo/reset?token=t3st") == 200 and code("/api/class/settings?token=t3st") == 200, "token set: actions work with ?token=")
        check(code("/api/alert/1/ack?token=wrong") == 403, "token set: wrong token refused")
        # credit-spending calls need the code too: header or query; the page sends X-Token
        body = json.dumps({"image": _b64.b64encode(page).decode(), "desk": "1"}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json"}), timeout=60); c1 = 200
        except urllib.error.HTTPError as exc:
            c1 = exc.code
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/check", data=body, headers={"Content-Type": "application/json", "X-Token": "t3st"}), timeout=120))
        check(c1 == 403 and r.get("lines") is not None, f"token set: /check refused without the code ({c1}), answers with X-Token")
        check(json.loads(get(base + "/source")[2]).get("token_required") is True, "token set: /source tells the page a code is required")
        check(code("/access", "GET") == 403 and code("/access?token=stale", "GET") == 403 and code("/access?token=t3st", "GET") == 200,
              "token set: /access says no without the code or with a stale one, yes with the code (free, no model call)")
    finally:
        locked.terminate(); locked.wait()
    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
