"""Local transport and tool-loop diagnostic; synthetic fixture only, no repo edits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from . import common, v2
from hamllm.ollama import OllamaClient, OllamaError, OllamaNotAdmitted

MODELS = ("qwen2.5-coder:14b", "gpt-oss:20b")
TOOLS = [
    {"type":"function","function":{"name":"read_file","description":"Read the fixture source.","parameters":{"type":"object","properties":{},"required":[]}}},
    {"type":"function","function":{"name":"replace_line","description":"Replace the fixture's single line with text.","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}},
    {"type":"function","function":{"name":"run_test","description":"Check whether the fixture has the required value.","parameters":{"type":"object","properties":{},"required":[]}}},
]
SCHEMA = {"type":"object","properties":{"tool":{"type":"string","enum":["read_file","replace_line","run_test"]},"text":{"type":"string"}},"required":["tool"],"additionalProperties":False}
TASK = "The fixture has one Python assignment. Change its value to 2. First call read_file, then replace_line, then run_test. Use the tools, not a prose answer. Stop when the test passes."
PLAIN = 'Return exactly one JSON object: {"tool":"read_file"}, {"tool":"replace_line","text":"value = 2"}, or {"tool":"run_test"}. No prose.'

def invoke(client, payload, endpoint, log, label):
    v2.wait_idle()
    if not v2.ADMIT():
        raise OllamaNotAdmitted("admission denied")
    content, thinking, calls = [], [], []
    done = None
    size = 0
    started = time.monotonic()
    # Use the existing bounded, cancellable transport; capture raw chunks locally.
    stream = client._stream(endpoint, payload, cancelled=None, admit=v2.MONITOR,
                            first_output_timeout=120, stall_timeout=60, total_timeout=240)
    try:
        for item in stream:
            line = json.dumps({"label":label,"chunk":item},ensure_ascii=False)
            size += len(line.encode())
            if size > 4_000_000:
                raise RuntimeError("response evidence limit exceeded")
            log.write(line+"\n")
            log.flush()
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            message = item.get("message", {})
            content.append(message.get("content", "") or item.get("response", "") or "")
            thinking.append(message.get("thinking", "") or item.get("thinking", "") or "")
            calls.extend(message.get("tool_calls", []) or [])
            if item.get("done") is True:
                done = item.get("done_reason", "stop")
                break
    finally:
        stream.close()
    if done is None:
        raise RuntimeError("incomplete stream")
    text = "".join(content)
    print(label, "done="+done, "content="+str(len(text)), "thinking="+str(sum(map(len,thinking))),
          "calls="+str(len(calls)), "secs="+str(round(time.monotonic()-started,1)), flush=True)
    if text:
        print("  content:", repr(text[:280]), flush=True)
    if calls:
        print("  tool_calls:", json.dumps(calls)[:500], flush=True)
    if done == "length":
        raise RuntimeError("truncated")
    return text, "".join(thinking), calls

def probe(client, model, mode, log):
    profile = v2.PROFILES[model]
    options = {"temperature":0,"num_ctx":profile["num_ctx"],"num_predict":profile["num_predict"]}
    base = {"model":model,"stream":True,"keep_alive":"5m","options":options}
    if profile["think"] is not None:
        base["think"] = profile["think"]
    messages = [{"role":"user","content":TASK + ("\n"+PLAIN if mode!="native" else "")}]
    value = "value = 1"
    stage = 0
    errors = 0
    for turn in range(1,7):
        label = f"{model} {mode} {turn}"
        if mode == "generate":
            p = dict(base, prompt="\n".join(m["role"]+": "+m["content"] for m in messages))
            endpoint = "/api/generate"
        else:
            p = dict(base, messages=messages)
            endpoint = "/api/chat"
            if mode == "native":
                p["tools"] = TOOLS
            else:
                p["format"] = SCHEMA
        try:
            text, thinking, calls = invoke(client,p,endpoint,log,label)
            if mode == "native":
                if len(calls)!=1:
                    raise ValueError("expected one native call")
                call = calls[0]["function"]
                name, args = call["name"], call["arguments"]
                if not isinstance(args,dict):
                    raise ValueError("arguments not object")
                msg = {"role":"assistant","content":text,"tool_calls":calls}
                if thinking:
                    msg["thinking"]=thinking
                messages.append(msg)
            else:
                obj = json.loads(v2.answer_text(text), object_pairs_hook=v2.unique_object)
                if not isinstance(obj,dict) or set(obj)-{"tool","text"}:
                    raise ValueError("invalid action")
                name = obj["tool"]
                args = {"text":obj["text"]} if "text" in obj else {}
                messages.append({"role":"assistant","content":text})
            if name=="read_file" and not args and stage==0:
                stage=1
                result=value
            elif name=="replace_line" and set(args)=={"text"} and isinstance(args["text"],str) and stage==1:
                value=args["text"].strip()
                stage=2
                result="Replacement applied."
            elif name=="run_test" and not args and stage==2:
                if value=="value = 2":
                    return "pass"
                result="FAIL: expected value = 2, got "+repr(value)
                stage=1
            else:
                raise ValueError("unexpected tool or sequence")
            messages.append({"role":"tool","tool_name":name,"content":result} if mode=="native"
                            else {"role":"user","content":"Tool result: "+result+"\nContinue with the next action."})
        except OllamaNotAdmitted:
            return "deferred"
        except (OllamaError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            print("  rejected:",type(exc).__name__,str(exc)[:200],flush=True)
            errors+=1
            if errors>=2:
                return "protocol_failed"
            # Native tool messages must remain paired; don't continue a malformed exchange.
            if mode=="native":
                return "protocol_failed"
            messages.append({"role":"user","content":"Previous action rejected. "+PLAIN})
    return "turn_limit"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",default="transport-probe-01")
    args=parser.parse_args()
    if not args.run.replace("-","").replace("_","").isalnum():
        parser.error("invalid run name")
    os.umask(0o077)
    out=common.STATE/"results-workshop"/args.run
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    client=OllamaClient(host="http://127.0.0.1:11434",timeout=240)
    with (common.STATE/"results-v2"/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        installed=client.installed()
        print("Ollama",client.version(),flush=True)
        with (out/"raw.jsonl").open("x",encoding="utf-8") as log:
            for model in MODELS:
                if not installed.get(model):
                    print("missing model",model,flush=True)
                    continue
                print("MODEL",model,installed[model],"capabilities",client.capabilities(model),flush=True)
                for mode in ("generate","schema","native"):
                    result=probe(client,model,mode,log)
                    print("RESULT",model,mode,result,flush=True)
                    if result=="deferred":
                        return
    print("Transport probe complete. No historical repair or authority granted.",flush=True)

if __name__=="__main__":
    main()
