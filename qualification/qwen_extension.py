"""Extend the successful Qwen 3.6 recruitment screen without changing the workshop."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from . import common, v2, workshop as w, workshop_adapted as a
from . import workshop_frozen as frozen, recruitment as recruit
from hamllm.ollama import OllamaClient

MODEL="qwen3.6:27b"
DIGEST="bcbdbd4bcf86f2c4a56cd1698fb31f9434f7dd99752f71b636c750aaa67a49a5"
SCREEN=("t062","t006")
PROFILE={"num_ctx":24576,"num_predict":10000,"think":None}

def run(out,screen):
    frozen.frozen_check()
    require=recruit.require
    prior=json.loads((common.STATE/"results-v2"/"v2-expanded-01.manifest.json").read_text())
    corpus=(common.CORPUS/"tasks.json").read_bytes()
    require(v2.digest(corpus)==prior["identity"]["corpus_sha256"],"corpus changed")
    require(v2.digest(Path(v2.__file__).read_bytes())==prior["identity"]["harness_sha256"],"v2 harness changed")
    ids=prior["tasks"]
    require(len(ids)==10 and len(set(ids))==10 and set(SCREEN)<=set(ids),"unexpected task selection")
    byid={t["id"]:t for t in json.loads(corpus)}
    manifest=json.loads((screen/"manifest.json").read_text())
    client=OllamaClient(host="http://127.0.0.1:11434",timeout=300)
    engine=client.version()
    require(engine==prior["identity"]["engine"]==manifest["engine"],"engine changed")
    recruit.identity(client,MODEL,DIGEST,engine)
    require(manifest["selected"].get(MODEL)==DIGEST and manifest["profile"]==PROFILE
            and manifest["corpus"]==v2.digest(corpus)
            and manifest["frozen_blobs"]==frozen.FROZEN_BLOBS
            and manifest["runner"]==v2.digest(Path(recruit.__file__).read_bytes())
            and manifest["tasks"]==list(SCREEN),"recruitment identity mismatch")
    transport=[json.loads(line) for line in (screen/"transport.jsonl").read_text().splitlines()]
    require(any(r["model"]==MODEL and r["mode"]=="native" and r["status"]=="pass" for r in transport),
            "native transport not demonstrated")
    rows=[r for r in map(json.loads,(screen/"results.jsonl").read_text().splitlines()) if r["model"]==MODEL]
    require(len(rows)==2 and {r["task"]:r["status"] for r in rows}=={"t062":"pass","t006":"tests_fail"}
            and all(r["mode"]=="native" for r in rows),"unexpected recruitment results")
    remaining=[tid for tid in ids if tid not in SCREEN]
    w.atomic_json(out/"manifest.json",{
        "model":MODEL,"digest":DIGEST,"engine":engine,"mode":"native","profile":PROFILE,
        "tasks":remaining,"screen":screen.name,"screen_results_sha256":v2.digest((screen/"results.jsonl").read_bytes()),
        "screen_manifest_sha256":v2.digest((screen/"manifest.json").read_bytes()),
        "corpus":v2.digest(corpus),"frozen_blobs":frozen.FROZEN_BLOBS,
        "runner":v2.digest(Path(__file__).read_bytes()),
        "turns":a.TURNS,"regressions":{tid:prior["regressions"][tid] for tid in ids},
        "authority":"none"})
    success=next(r for r in rows if r["task"]=="t062")
    name=MODEL.replace(":","-")+"-t062.candidate.json"
    require(success["candidate"]==name,"candidate name mismatch")
    path=screen/name
    require(path.is_file() and not path.is_symlink(),"candidate missing or symlink")
    require(v2.digest(path.read_bytes())==success["candidate_sha256"],"candidate digest mismatch")
    data=json.loads(path.read_text())
    task=byid["t062"]
    require(data["parent"]==task["parent"] and bool(data["files"]) and
            set(data["files"])<=set(task["src"]),"candidate scope or parent mismatch")
    for rel,source in data["files"].items():
        compile(source,rel,"exec",dont_inherit=True)
    status,verification=w.verify(task,data["files"],prior["regressions"]["t062"])
    print("REPLAY",MODEL,"t062",status,verification,flush=True)
    print(data["diff"][:12000],flush=True)
    v2.append(out/"screen-replay.jsonl",{"task":"t062","status":status,"verification":verification,
              "candidate_sha256":success["candidate_sha256"]})
    if status!="pass":
        return 75 if status=="deferred" else 1
    print("=== Historical controls ===",flush=True)
    for tid in remaining:
        state,_=v2.baseline(byid[tid])
        print("BASELINE",tid,state,flush=True)
        require(state=="eligible","baseline failed: "+tid+" "+state)
    v2.PROFILES[MODEL]=dict(PROFILE)
    a.MODES[MODEL]="native"
    counts=Counter()
    print("=== Frozen Qwen 3.6 workshop ===",flush=True)
    with (out/"raw.jsonl").open("x",encoding="utf-8") as raw:
        for tid in remaining:
            recruit.identity(client,MODEL,DIGEST,engine)
            task=byid[tid]
            print("START",MODEL,tid,flush=True)
            status,trace,verification,changes,diff=a.trial(task,MODEL,client,prior["regressions"][tid],raw)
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
                return 75
            if counts["protocol_or_transport_error"]>=2:
                print("Stopping after two transport failures; partial evidence preserved.",flush=True)
                return 1
    print("FINAL",json.dumps(dict(counts),sort_keys=True),flush=True)
    print("Combined screen and extension:",1+counts["pass"],"/",len(ids),"passing; no production authority.",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--screen",required=True)
    p.add_argument("--run",required=True)
    args=p.parse_args()
    for name in (args.screen,args.run):
        recruit.require(name.replace("-","").replace("_","").isalnum(),"invalid run name")
    os.umask(0o077)
    base=common.STATE/"results-workshop"
    out=base/args.run
    screen=base/args.screen
    with (common.STATE/"results-v2"/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recruit.require(screen.is_dir() and not screen.is_symlink(),"screen absent")
        frozen.frozen_check()
        out.mkdir(mode=0o700,exist_ok=False)
        a.self_test()
        w.preflight()
        return run(out,screen)

if __name__=="__main__":
    raise SystemExit(main())
