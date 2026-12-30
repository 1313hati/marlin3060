#!/usr/bin/env python3
"""Marlin speed probe: decode + prefill timings on :8091, official system prompt."""
import json, os, sys, time, urllib.request
BASE = "http://127.0.0.1:8091"
OUT = "/home/hati/code/llmlab/research-log/marlin/data/speed_probes.jsonl"
MAXTOK = int(os.environ.get("PROBE_MAX", "768"))
TEMP = float(os.environ.get("PROBE_TEMP", "0.0"))
SYS = "Think concisely and directly inside <think>. Give a clear final answer."
PROMPTS = [
    "Write a Python function that merges overlapping intervals, with docstrings and examples.",
    "Explain how a hash table resolves collisions using open addressing, with a short code example in Python.",
    "Write a JavaScript debounce function with a cancel method, JSDoc and two usage examples.",
]

def chat(content, max_tokens=MAXTOK, temp=TEMP, timeout=600):
    body = {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": temp, "top_p": 0.95, "top_k": 20,
            "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0, "cache_prompt": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    wall = time.time() - t0
    tm = d.get("timings") or {}
    msg = d["choices"][0]["message"]
    return {"wall_s": round(wall, 2), "prompt_n": tm.get("prompt_n"),
            "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
            "predicted_n": tm.get("predicted_n"), "decode_tps": round(tm.get("predicted_per_second", 0), 1),
            "draft_n": tm.get("draft_n"),
            "draft_acc": round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None,
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "content_chars": len(msg.get("content") or ""),
            "final_tokens": d.get("usage", {}).get("completion_tokens"),
            "finish": d["choices"][0].get("finish_reason")}

if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = []
    chat("Reply with OK.", max_tokens=8, temp=0.0)  # warm
    for i, p in enumerate(PROMPTS[:reps]):
        r = chat(p, max_tokens=MAXTOK)
        r.update({"label": label, "i": i, "max_tokens": MAXTOK, "temp": TEMP})
        out.append(r)
        print(json.dumps(r), flush=True)
    rec = {"label": label, "reps": len(out),
           "avg_decode_tps": round(sum(r["decode_tps"] for r in out) / len(out), 1),
           "avg_prefill_tps": round(sum(r["prefill_tps"] for r in out) / len(out), 1),
           "avg_gen_tokens": round(sum((r["final_tokens"] or 0) for r in out) / len(out), 1),
           "avg_wall_s": round(sum(r["wall_s"] for r in out) / len(out), 2),
           "avg_reasoning_chars": round(sum(r["reasoning_chars"] for r in out) / len(out), 1),
           "draft_acc": (round(sum(r["draft_acc"] for r in out if r["draft_acc"] is not None) /
                         max(1, sum(1 for r in out if r["draft_acc"] is not None)), 3) if any(r["draft_acc"] is not None for r in out) else None),
           "rows": out}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("SUMMARY " + json.dumps({k: rec[k] for k in ("label", "avg_decode_tps", "avg_prefill_tps", "avg_gen_tokens", "avg_wall_s", "avg_reasoning_chars", "draft_acc")}), flush=True)
