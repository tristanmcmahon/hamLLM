"""Review prior Qwen candidates and run a paired workshop-held-out trial.

No modifications to the frozen workshop, no production authority, no model pulls.
The corpus is the existing v1 corpus; held-out means not previously used in this
workshop, not necessarily unseen by the models or by earlier harnesses.
"""
from __future__ import annotations
import argparse
from collections import Counter
import difflib
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from . import common, tasks, v2, workshop as w, workshop_adapted as a
from . import workshop_frozen as frozen, qwen_extension as q
from hamllm.ollama import OllamaClient

MODELS=(q.MODEL,"gpt-oss:20b")
LIMIT=4

def load(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def require(ok,message):
    if not ok:
        raise SystemExit(message)

def metrics(raw,model,tid):
    items=[r["chunk"] for r in rows(raw)
           if r["label"].startswith(model+"/"+tid+"/") and r["chunk"].get("done") is True]
    result={"completed_generations":len(items)}
    for key in ("total_duration","load_duration","prompt_eval_count","eval_count"):
        values=[r[key] for r in items if isinstance(r.get(key),(float,int))]
        if values:
            result[key+"_sum"]=sum(values)
            result[key+"_samples"]=len(values)
    return result

def review(out,screen,extension,byid,regressions):
    sources=[(screen,r) for r in rows(screen/"results.jsonl") if r["model"]==q.MODEL]
    sources += [(extension,r) for r in rows(extension/"results.jsonl") if r["model"]==q.MODEL]
    require(len(sources)==10 and len({r["task"] for _,r in sources})==10,
            "Qwen ten-task evidence incomplete")
    require(sum(r["status"]=="pass" for _,r in sources)==7,"unexpected Qwen pass count")
    for run,r in sources:
        tid=r["task"]
        m=metrics(run/"raw.jsonl",q.MODEL,tid)
        v2.append(out/"prior-metrics.jsonl",{"task":tid,"status":r["status"],**m})
        print("METRICS",tid,r["status"],json.dumps(m),flush=True)
        if r["status"]!="pass":
            continue
        name=q.MODEL.replace(":","-")+"-"+tid+".candidate.json"
        require(r["candidate"]==name,"candidate name mismatch")
        p=run/name
        require(p.is_file() and not p.is_symlink(),"candidate missing or symlink")
        require(v2.digest(p.read_bytes())==r["candidate_sha256"],"candidate digest mismatch")
        data=load(p)
        task=byid[tid]
        require(data["parent"]==task["parent"] and bool(data["files"]) and
                set(data["files"])<=set(task["src"]),"candidate scope or parent mismatch")
        root=tasks._prepared(task)
        try:
            diff=""
            for rel,source in sorted(data["files"].items()):
                compile(source,rel,"exec",dont_inherit=True)
                before=v2.source(root,rel,set(task["src"]))
                require(before!=source,"candidate contains unchanged file")
                diff+="".join(difflib.unified_diff(before.splitlines(keepends=True),
                         source.splitlines(keepends=True),fromfile="a/"+rel,tofile="b/"+rel))
            require(diff==data["diff"],"stored diff mismatch")
        finally:
            shutil.rmtree(root,ignore_errors=True)
        status,verification=w.verify(task,data["files"],regressions[tid])
        print("REPLAY",tid,status,verification,flush=True)
        print(diff[:16000],flush=True)
        v2.append(out/"review.jsonl",{"task":tid,"status":status,"verification":verification,
                  "candidate_sha256":r["candidate_sha256"],"diff_sha256":v2.digest(diff.encode()),
                  "review_status":"mechanical_replay_only"})
        if status!="pass":
            return 75 if status=="deferred" else 1
    return 0

def run(out,screen,extension,review_only):
    frozen.frozen_check()
    corpus=(common.CORPUS/"tasks.json").read_bytes()
    byid={t["id"]:t for t in json.loads(corpus)}
    prior=load(common.STATE/"results-v2"/"v2-expanded-01.manifest.json")
    ident=prior["identity"]
    require(v2.digest(corpus)==ident["corpus_sha256"],"corpus changed")
    require(v2.digest(Path(v2.__file__).read_bytes())==ident["harness_sha256"],"v2 changed")
    sm,em=load(screen/"manifest.json"),load(extension/"manifest.json")
    require(em["screen"]==screen.name and
            em["screen_manifest_sha256"]==v2.digest((screen/"manifest.json").read_bytes()) and
            em["screen_results_sha256"]==v2.digest((screen/"results.jsonl").read_bytes()),
            "extension screen identity mismatch")
    require(em["digest"]==sm["selected"][q.MODEL]==q.DIGEST and
            em["profile"]==sm["profile"]==q.PROFILE and
            em["engine"]==sm["engine"]==ident["engine"] and
            em["corpus"]==sm["corpus"]==v2.digest(corpus) and
            em["frozen_blobs"]==sm["frozen_blobs"]==frozen.FROZEN_BLOBS and
            em["turns"]==a.TURNS and em["mode"]=="native",
            "prior evidence identity mismatch")
    require(em["regressions"]==prior["regressions"],"regression map changed")
    client=OllamaClient(host="http://127.0.0.1:11434",timeout=300)
    engine=client.version()
    digests={q.MODEL:q.DIGEST,"gpt-oss:20b":ident["models"]["gpt-oss:20b"]}
    require(engine==ident["engine"],"engine changed")
    for m,d in digests.items():
        require(client.installed().get(m)==d,"model identity changed: "+m)
    print("=== Seven candidate replay and recorded inference metrics ===",flush=True)
    status=review(out,screen,extension,byid,prior["regressions"])
    if status or review_only:
        return status
    print("=== Select workshop-held-out cases before any new inference ===",flush=True)
    selected=[]
    regression_map={}
    excluded=set(prior["tasks"])
    # Stable selection independent of model outcomes. Only behavioural fixes
    # with fresh pass/fail controls and at least one unchanged regression.
    for task in sorted(byid.values(),key=lambda t:v2.digest(("workshop-holdout-01:"+t["id"]).encode())):
        tid=task["id"]
        if tid in excluded or task.get("kind")!="fix" or task.get("failure_mode")!="behaviour":
            continue
        state,_=v2.baseline(task)
        print("SELECT",tid,state,flush=True)
        if state!="eligible":
            continue
        regs=v2.regression_modules(task)
        if not regs:
            print("EXCLUDE",tid,"no unchanged passing regression module",flush=True)
            continue
        selected.append(tid)
        regression_map[tid]=regs
        if len(selected)==LIMIT:
            break
    require(bool(selected),"no eligible holdout cases with regressions; no inference dispatched")
    if len(selected)<LIMIT:
        print("LIMITED SAMPLE",len(selected),"of",LIMIT,"requested; retain all eligibility controls",flush=True)
    profiles={q.MODEL:dict(q.PROFILE),"gpt-oss:20b":dict(v2.PROFILES["gpt-oss:20b"])}
    w.atomic_json(out/"manifest.json",{
        "screen":screen.name,"extension":extension.name,"corpus":v2.digest(corpus),
        "engine":engine,"models":digests,"profiles":profiles,"tasks":selected,
        "regressions":regression_map,"frozen_blobs":frozen.FROZEN_BLOBS,
        "runner":v2.digest(Path(__file__).read_bytes()),"turns":a.TURNS,
        "holdout_scope":"not in v2 ten-task workshop set; may have appeared in v1",
        "requested_count":LIMIT,"actual_count":len(selected),
        "authority":"none"})
    print("SELECTED",selected,flush=True)
    counts={m:Counter() for m in MODELS}
    stopped=set()
    with (out/"raw.jsonl").open("x",encoding="utf-8") as raw:
        for tid in selected:
            for model in MODELS:
                if model in stopped:
                    continue
                require(client.version()==engine and client.installed().get(model)==digests[model],
                        "identity changed")
                v2.PROFILES[model]=dict(profiles[model])
                a.MODES[model]="native"
                print("START",model,tid,flush=True)
                start=time.monotonic()
                task=byid[tid]
                status,trace,verification,changes,diff=a.trial(task,model,client,regression_map[tid],raw)
                raw.flush()
                rec={"model":model,"task":tid,"mode":"native","status":status,
                     "trace":trace,"verification":verification,"wall_seconds":round(time.monotonic()-start,2),
                     "metrics":metrics(out/"raw.jsonl",model,tid)}
                if changes:
                    p=out/(model.replace(":","-")+"-"+tid+".candidate.json")
                    w.atomic_json(p,{"parent":task["parent"],"files":changes,"diff":diff})
                    rec["candidate"]=p.name
                    rec["candidate_sha256"]=v2.digest(p.read_bytes())
                v2.append(out/"results.jsonl",rec)
                counts[model][status]+=1
                print("RESULT",model,tid,status,verification,"seconds",rec["wall_seconds"],flush=True)
                if status=="deferred":
                    return 75
                if counts[model]["protocol_or_transport_error"]>=2:
                    stopped.add(model)
                    print("STOPPED",model,"two transport failures",flush=True)
    for model in MODELS:
        print("FINAL",model,dict(counts[model]),"attempted",sum(counts[model].values()),"/",len(selected),flush=True)
    print("No production authority. Independent semantic review remains required.",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    p.add_argument("--screen",required=True)
    p.add_argument("--extension",required=True)
    p.add_argument("--review-only",action="store_true")
    args=p.parse_args()
    for name in (args.run,args.screen,args.extension):
        require(name.replace("-","").replace("_","").isalnum(),"invalid run name")
    os.umask(0o077)
    base=common.STATE/"results-workshop"
    out,screen,extension=(base/name for name in (args.run,args.screen,args.extension))
    with (common.STATE/"results-v2"/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(all(p.is_dir() and not p.is_symlink() for p in (screen,extension)),"prior run absent")
        frozen.frozen_check()
        out.mkdir(mode=0o700,exist_ok=False)
        a.self_test()
        w.preflight()
        return run(out,screen,extension,args.review_only)

if __name__=="__main__":
    raise SystemExit(main())
