"""Run models over the validated corpus. Resumable, idle-gated, one GPU job at a time.

    python3 -m qualification.run --models qwen2.5-coder:14b gemma4:12b --kinds diagnose repair testgen --limit 20
    python3 -m qualification.run --models qwen3.6:27b --split heldout --run heldout-v1
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.request

from .common import RESULTS, load_tasks
from . import importer, tasks as T

OLLAMA = "http://localhost:11434/api/generate"
NUM_CTX, NUM_PREDICT, CALL_TIMEOUT = 16384, 6000, 900
SCRIPTED_CTX, SCRIPTED_PREDICT = 65536, 24000  # a whole-file merge answer is as long as its conflicted files


def idle():
    try:
        out = subprocess.run(["helix-resources", "status"], capture_output=True, text=True, timeout=20).stdout
        return out.strip().split("\n")[0].startswith("idle")
    except Exception:
        return False


def wait_idle(log):
    waited = 0
    while not idle():
        if waited % 600 == 0:
            log("host not idle (gaming or resource arbiter busy); waiting")
        time.sleep(30)
        waited += 30


def ask(model, text, num_ctx=NUM_CTX, num_predict=NUM_PREDICT):
    body = json.dumps({"model": model, "prompt": text, "stream": False, "keep_alive": "5m",
                       "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict}}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"}),
                                         timeout=CALL_TIMEOUT))
    ans = r.get("response") or ""
    ans = ans.split("</think>")[-1]
    return {"answer": ans, "secs": round(time.time() - t, 1), "out_tokens": r.get("eval_count"),
            "prompt_tokens": r.get("prompt_eval_count"), "truncated": r.get("done_reason") == "length",
            "tok_s": round(r["eval_count"] / (r["eval_duration"] / 1e9), 1) if r.get("eval_duration") else None}


def unload(model):
    subprocess.run(["curl", "-s", "localhost:11434/api/generate", "-d", json.dumps({"model": model, "keep_alive": 0})],
                   capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--kinds", nargs="+", default=["diagnose", "repair", "testgen"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--run", default="main")
    ap.add_argument("--mode", choices=("behaviour", "all"), default="all")
    ap.add_argument("--split", choices=("visible", "heldout"), default="visible",
                    help="heldout runs the evaluation-only cases with their own verifiers (kind 'scripted')")
    a = ap.parse_args()
    if "scripted" in a.kinds and a.split != "heldout":
        ap.error("kind 'scripted' exists only for --split heldout")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / ("%s.jsonl" % a.run)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["task"], r["kind"]))
    if a.split == "heldout":
        tasks, a.kinds = [importer.task(i) for i in importer.heldout_ids()], ["scripted"]
    else:
        tasks = load_tasks()
    if a.mode == "behaviour":
        tasks = [t for t in tasks if t["failure_mode"] == "behaviour"]
    if a.limit:
        tasks = tasks[:a.limit]
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    for model in a.models:
        for kind in a.kinds:
            for t in tasks:
                if (model, t["id"], kind) in done:
                    continue
                if kind == "testgen" and t["failure_mode"] != "behaviour":
                    continue  # an interface-missing task makes a discriminating test trivial
                text, w = T.prompt(t, kind)
                rec = {"model": model, "task": t["id"], "kind": kind, "repo": t["repo"], "task_kind": t["kind"],
                       "failure_mode": t["failure_mode"], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                try:
                    if text is None:
                        rec.update(skipped="prompt too large")
                    else:
                        wait_idle(log)
                        try:
                            r = ask(model, text, *((SCRIPTED_CTX, SCRIPTED_PREDICT) if kind == "scripted" else ()))
                        except Exception as exc:
                            rec.update(error="model call failed: %s" % str(exc)[:80])
                            wait_idle(log)
                            time.sleep(20)
                        else:
                            ok, why = T.score(t, kind, r.pop("answer"), w)
                            rec.update(r, passed=ok, reason=why)
                finally:
                    shutil.rmtree(w, ignore_errors=True)
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                log("%s %s %s -> %s" % (model, t["id"], kind, rec.get("passed", rec.get("skipped", rec.get("error")))))
        unload(model)


if __name__ == "__main__":
    main()
