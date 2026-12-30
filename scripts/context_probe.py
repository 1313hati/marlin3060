#!/usr/bin/env python3
"""Marlin long-context probe: 3-fact retrieval at a target token count on :8091."""
import json, sys, time, urllib.request
BASE = "http://127.0.0.1:8091"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
OUT = "/home/hati/code/llmlab/research-log/marlin/data/context.jsonl"
FACTS = [
    ("blue cluster deployment code", "ORBIT-7731", "NOTE 41"),
    ("migration window", "Thursday 03:40 UTC", "NOTE 118"),
    ("rollback owner", "Mira Kowalski", "NOTE 207"),
]
filler = [
    "The service reads its configuration at startup, validates the schema, and keeps a bounded queue of pending jobs. ",
    "Each worker records timing counters and a checksum of the payload so that a retry can be deduplicated safely. ",
    "When a dependency is slow the caller backs off with jitter, and the operator sees the missed deadline in the dashboard. ",
    "The storage layer keeps immutable segments, compacts them in the background, and publishes an index after each flush. ",
    "A deterministic replay of the request log is used in staging before any change to the scheduling policy is accepted. ",
]
def count_tokens(text):
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return len(json.load(r).get("tokens", []))
chunk = "".join(filler)
target_chars = max(2000, int(TARGET * 3.4))
sections, i, total = [], 0, 0
while total < target_chars:
    s = f"Section {i:03d}: {chunk} (record {i:03d})\n"
    sections.append(s); total += len(s); i += 1
part_text = "".join(sections)
n = len(part_text)
out, last = [], 0
for k, cut in enumerate([int(n * 0.20), int(n * 0.50), int(n * 0.80)]):
    out.append(part_text[last:cut])
    out.append(f"\nNOTE {FACTS[k][2].split()[1]}: the {FACTS[k][0]} is {FACTS[k][1]}.\n")
    last = cut
out.append(part_text[last:])
prompt = ("The following is a long engineering operations handoff. Read it carefully and use only its content.\n\n"
          + "".join(out) +
          "\n\nThe handoff is complete. List three facts from the handoff, one per line, in this order: "
          "blue cluster deployment code; migration window; rollback owner. Use the exact values from the notes. Do not guess.")
toks = count_tokens(prompt)
rec = {"target_tokens": TARGET, "prompt_tokens_est": toks, "prompt_chars": len(prompt)}
print("prompt tokens", toks, flush=True)
body = {"messages": [{"role": "system", "content": "Think concisely and directly inside <think>. Give a clear final answer."},
                     {"role": "user", "content": prompt}],
        "max_tokens": 700, "temperature": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 0.0, "repeat_penalty": 1.0, "cache_prompt": False}
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    wall = time.time() - t0
    tm = d.get("timings") or {}
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    rec.update({"ok": True, "wall_s": round(wall, 2), "usage": d.get("usage"),
                "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
                "decode_tps": round(tm.get("predicted_per_second", 0), 1),
                "predicted_n": tm.get("predicted_n"), "finish": d["choices"][0].get("finish_reason"),
                "answer": content[-500:], "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "facts_found": {f[0]: (f[1] in content) for f in FACTS},
                "facts_all": sum(1 for f in FACTS if f[1] in content)})
except Exception as e:
    rec.update({"ok": False, "error": str(e)[:400], "wall_s": round(time.time() - t0, 2)})
print(json.dumps(rec, ensure_ascii=False), flush=True)
with open(OUT, "a") as f:
    f.write(json.dumps(rec) + "\n")
