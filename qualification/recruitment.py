"""Recruitment screen using the frozen workshop, no model pulls or paid inference."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
from . import common, v2, workshop as w, workshop_adapted as a
from . import workshop_frozen as frozen, transport_probe as probe
from hamllm.ollama import OllamaClient

CANDIDATES = ("qwen3.6:27b", "gemma4:12b", "deepseek-r1:8b")
TASKS = ("t062", "t006")
# Initial profiles, not optimised. Preserve the incumbent's resource ceilings.
PROFILE = {"num_ctx":24576,"num_predict":10000,"think":None}

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def identity(client, model, digest, engine):
    require(client.version()==engine and client.installed().get(model)==digest,
            "model or engine changed: "+model)

def run(out):
    frozen.frozen_check()
    prior = json.loads((common.STATE/"results-v2"/"v2-expanded-01.manifest.json").read_text())
    corpus = (common.CORPUS/"tasks.json").read_bytes()
    require(v2.digest(corpus)==prior["identity"]["corpus_sha256"],"corpus changed")
    require(v2.digest(Path(v2.__file__).read_bytes())==prior["identity"]["harness_sha256"],"v2 harness changed")
    require(set(TASKS)<=set(prior["tasks"]),"comparison tasks absent")
    byid={t["id"]:t for t in json.loads(corpus)}
    client=OllamaClient(host="http://127.0.0.1:11434",timeout=300)
    engine=client.version()
    require(engine==prior["identity"]["engine"],"Ollama changed")
    installed=client.installed()
    selected={model:installed[model] for model in CANDIDATES if installed.get(model)}
    w.atomic_json(out/"manifest.json",{
        "engine":engine,"installed":installed,"selected":selected,
        "tasks":list(TASKS),"profile":PROFILE,"corpus":v2.digest(corpus),
        "frozen_blobs":frozen.FROZEN_BLOBS,"runner":v2.digest(Path(__file__).read_bytes()),
        "reference":{"gpt-oss:20b":{"t062":"pass","t006":"tests_fail"}},
        "selection_rule":"native preferred if both pass; require successful fixture loop",
        "authority":"none"})
    print("=== Installed models ===",flush=True)
    for model,digest in installed.items():
        print(model,digest,flush=True)
    if not selected:
        print("No selected candidates installed; no pulls attempted.",flush=True)
        return 0
    print("=== Historical controls ===",flush=True)
    for tid in TASKS:
        state,_=v2.baseline(byid[tid])
        require(state=="eligible","baseline failed: "+tid+" "+state)
        print("BASELINE",tid,state,flush=True)
    with (out/"raw.jsonl").open("x",encoding="utf-8") as raw:
        for model,digest in selected.items():
            identity(client,model,digest,engine)
            print("=== RECRUIT",model,client.capabilities(model),"===",flush=True)
            # Configuration only, in this isolated process; frozen files untouched.
            v2.PROFILES[model]=dict(PROFILE)
            outcomes={}
            for mode in ("native","schema"):
                status=probe.probe(client,model,mode,raw)
                outcomes[mode]=status
                v2.append(out/"transport.jsonl",{"model":model,"mode":mode,"status":status})
                print("TRANSPORT",model,mode,status,flush=True)
                if status=="deferred":
                    return 75
            eligible=[mode for mode in ("native","schema") if outcomes[mode]=="pass"]
            if not eligible:
                print("SCREENED OUT",model,"no compatible tested adapter",flush=True)
                continue
            a.MODES[model]=eligible[0]
            for tid in TASKS:
                identity(client,model,digest,engine)
                task=byid[tid]
                print("START",model,a.MODES[model],tid,flush=True)
                status,trace,verification,changes,diff=a.trial(
                    task,model,client,prior["regressions"][tid],raw)
                rec={"model":model,"mode":a.MODES[model],"task":tid,
                     "status":status,"trace":trace,"verification":verification}
                if changes:
                    name=model.replace(":","-")+"-"+tid+".candidate.json"
                    path=out/name
                    w.atomic_json(path,{"parent":task["parent"],"files":changes,"diff":diff})
                    rec["candidate"]=name
                    rec["candidate_sha256"]=v2.digest(path.read_bytes())
                v2.append(out/"results.jsonl",rec)
                print("RESULT",model,tid,status,verification,flush=True)
                if status=="deferred":
                    return 75
                if status=="protocol_or_transport_error":
                    print("Stopping this recruit after workshop transport failure.",flush=True)
                    break
    print("=== Recruitment screen complete; no production authority ===",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    args=p.parse_args()
    require(args.run.replace("-","").replace("_","").isalnum(),"invalid run name")
    os.umask(0o077)
    out=common.STATE/"results-workshop"/args.run
    with (common.STATE/"results-v2"/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen.frozen_check()
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        a.self_test()
        w.preflight()
        return run(out)

if __name__=="__main__":
    raise SystemExit(main())
