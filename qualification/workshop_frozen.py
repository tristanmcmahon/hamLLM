"""Frozen GPT-OSS workshop extension; no new tools or engineering authority."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path

from . import common, tasks, v2, workshop as w, workshop_adapted as a
from hamllm.ollama import OllamaClient

MODEL = "gpt-oss:20b"
SMOKE = ("t053", "t032")
FROZEN_BLOBS = {
    "qualification/workshop_adapted.py": "391eb941327d853371a95400bc0b69098897dc83",
    "qualification/workshop.py": "611405651c5d536d946c4f4dec3e35f94ec559d6",
    "qualification/v2.py": "637aa596cc958ca819be7ebc8776f49cf6be12eb",
    "qualification/common.py": "76f1d539c324967e123dcee52107d5c625273238",
    "qualification/tasks.py": "d52d8394911aab04dbcf212394e8882c9fe316f7",
    "src/hamllm/ollama.py": "2ba881c3cb0967b09a23e983612fbb4124287c21",
}

def load(path):
    return json.loads(path.read_text())

def require(condition, message):
    if not condition:
        raise SystemExit(message)

def frozen_check():
    root = Path(__file__).resolve().parent.parent
    for rel, expected in FROZEN_BLOBS.items():
        data = (root/rel).read_bytes()
        actual = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        require(actual == expected, "frozen machinery changed: "+rel)

def run(out, pilot):
    frozen_check()
    corpus = (common.CORPUS/"tasks.json").read_bytes()
    prior = load(common.STATE/"results-v2"/"v2-expanded-01.manifest.json")
    ident = prior["identity"]
    require(v2.digest(corpus)==ident["corpus_sha256"], "corpus changed")
    require(v2.digest(Path(v2.__file__).read_bytes())==ident["harness_sha256"], "v2 harness changed")
    ids = prior["tasks"]
    require(len(ids)==10 and len(set(ids))==10 and set(SMOKE)<=set(ids), "unexpected benchmark selection")
    remaining = [tid for tid in ids if tid not in SMOKE]
    byid = {t["id"]:t for t in json.loads(corpus)}
    client = OllamaClient(host="http://127.0.0.1:11434",timeout=300)
    models = {m:client.installed().get(m) for m in a.MODES}
    require(models==ident["models"] and client.version()==ident["engine"], "model or engine changed")

    pm = load(pilot/"manifest.json")
    require(pm["models"]==models and pm["engine"]==client.version()
            and pm["harness"]==v2.digest(Path(a.__file__).read_bytes())
            and pm["corpus"]==v2.digest(corpus)
            and pm["tasks"]==list(SMOKE) and pm["turns"]==a.TURNS
            and pm["modes"]=={MODEL:"native"}, "pilot identity mismatch")
    rows = [json.loads(line) for line in (pilot/"results.jsonl").read_text().splitlines()]
    require(len(rows)==2 and {r["task"] for r in rows}==set(SMOKE)
            and all(r["model"]==MODEL and r["mode"]=="native" and r["status"]=="pass" for r in rows),
            "pilot is not two successful frozen trials")
    w.atomic_json(out/"manifest.json", {
        "model": MODEL, "models": models, "engine": client.version(),
        "tasks": remaining, "pilot": pilot.name,
        "pilot_manifest_sha256":v2.digest((pilot/"manifest.json").read_bytes()),
        "pilot_results_sha256":v2.digest((pilot/"results.jsonl").read_bytes()),
        "corpus":v2.digest(corpus), "frozen_blobs":FROZEN_BLOBS,
        "runner_sha256":v2.digest(Path(__file__).read_bytes()),"turns":a.TURNS,
        "regressions":{tid:prior["regressions"][tid] for tid in ids},
        "authority":"none",
    })
    print("=== Replaying the two successful candidates (no inference) ===",flush=True)
    for r in rows:
        tid=r["task"]
        task=byid[tid]
        name=r["candidate"]
        require(name==MODEL.replace(":","-")+"-"+tid+".candidate.json","candidate name mismatch")
        path=pilot/name
        require(path.is_file() and not path.is_symlink(), "candidate missing or symlink")
        require(v2.digest(path.read_bytes())==r["candidate_sha256"], "candidate digest mismatch")
        data=load(path)
        require(data["parent"]==task["parent"], "candidate parent mismatch")
        require(bool(data["files"]) and set(data["files"])<=set(task["src"]), "candidate scope mismatch")
        for rel,source in data["files"].items():
            compile(source,rel,"exec",dont_inherit=True)
        status,verification=w.verify(task,data["files"],prior["regressions"][tid])
        v2.append(out/"pilot-replay.jsonl",{"task":tid,"status":status,"verification":verification,
                 "candidate_sha256":r["candidate_sha256"]})
        print("REPLAY",tid,status,verification,flush=True)
        print(data["diff"][:12000],flush=True)
        if status!="pass":
            print("Pilot replay did not pass; no additional inference.",flush=True)
            return 75 if status=="deferred" else 1
    print("=== Re-establishing historical controls ===",flush=True)
    for tid in remaining:
        state,_=v2.baseline(byid[tid])
        print("BASELINE",tid,state,flush=True)
        require(state=="eligible", "baseline failed: "+tid+" "+state)

    print("=== Frozen workshop: remaining eight historical tasks ===",flush=True)
    counts=Counter()
    with (out/"raw.jsonl").open("x",encoding="utf-8") as raw:
        for tid in remaining:
            task=byid[tid]
            print("START",MODEL,tid,flush=True)
            status,trace,verification,changes,diff=a.trial(
                task,MODEL,client,prior["regressions"][tid],raw)
            rec={"model":MODEL,"mode":"native","task":tid,"status":status,
                 "trace":trace,"verification":verification}
            if changes:
                path=out/(MODEL.replace(":","-")+"-"+tid+".candidate.json")
                w.atomic_json(path,{"parent":task["parent"],"files":changes,"diff":diff})
                rec["candidate"]=path.name
                rec["candidate_sha256"]=v2.digest(path.read_bytes())
            v2.append(out/"results.jsonl",rec)
            counts[status]+=1
            print("RESULT",MODEL,tid,status,verification,flush=True)
            print("PROGRESS",sum(counts.values()),"/",len(remaining),dict(counts),flush=True)
            if status=="deferred":
                print("Resource deferral; partial evidence preserved.",flush=True)
                return 75
            if counts["protocol_or_transport_error"]>=2:
                print("Two transport failures; stopping further inference.",flush=True)
                return 1
    print("FINAL",json.dumps(dict(counts),sort_keys=True),flush=True)
    print("No authority granted. Fresh replay is not independent human review.",flush=True)
    return 0

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    parser.add_argument("--pilot",required=True)
    args=parser.parse_args()
    for name in (args.run,args.pilot):
        require(name.replace("-","").replace("_","").isalnum(),"invalid run name")
    os.umask(0o077)
    base=common.STATE/"results-workshop"
    out=base/args.run
    pilot=base/args.pilot
    with (common.STATE/"results-v2"/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(pilot.is_dir() and not pilot.is_symlink(),"pilot absent")
        frozen_check()
        out.mkdir(mode=0o700,exist_ok=False)
        a.self_test()
        w.preflight()
        return run(out,pilot)

if __name__=="__main__":
    raise SystemExit(main())
