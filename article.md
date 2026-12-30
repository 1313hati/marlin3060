# It's fast, it holds 256K, and it can't code: Marlin-4B and 9B on a 12 GB RTX 3060

[image 1: cover: Marlin-4B and Marlin-9B on one RTX 3060 12 GB — 94 tok/s, 256K context, and a coding wall.]

A 2.6 GB model that claims to beat 24B models, decode at 115 tok/s on an M4 Max and hold 256K context sounds like the release of the month. Marlin-4B does most of that on a 12 GB RTX 3060 — and then falls hard on the thing most of us actually do with a small model: write code.

I put both Marlin-4B and Marlin-9B on the 3060, pushed the llama.cpp stack to its limits, filled a context window to 236K tokens, and ran our own 46-problem coding benchmark and 50-case tool-calling suite. The short version: **94 tok/s, 256K context on the card, 86% on tools, and 34.8% on code**. The speed and context are real. The coding score is the honest wall.

Here is the full recipe, every number, and when this model is worth your disk.

## What Marlin actually is

Marlin is a silent-reasoning fine-tune of Qwen3.5 by SimeronAI (Simeron Technologies), Apache 2.0, released 29 December 2026 with the paper arXiv:2612.39723. It adds **zero parameters**. The idea is recurrent KV memory: the model projects its hidden state onto a small blend of input embeddings, puts those slots right after the start token, and reuses them in later loops. Reasoning happens inside a bounded internal budget (512 slots) and the reply stays short.

Two sizes matter on consumer hardware:

- **Marlin-4B** — Qwen3.5-4B base, 32 layers, hidden size 2,560, 16 query heads / 4 KV heads, 248,320 vocabulary, 262,144 context. Q4_K_M is **2.6 GB**, IQ3_M is **2.0 GB**, BF16 is 7.9 GB.
- **Marlin-9B** — Qwen3.5-9B base, 32 layers, hidden size 4,096. Q4_K_M is **5.3 GB**, Q6_K 7.36 GB, BF16 17.0 GB.
- A third sibling, **Marlin-4B-Dory**, is built on NVIDIA Dory 2.0-4B; only a README was listed, so it is not in this test.

The vendor numbers are strong: 4B at 66.0% on a six-exam average (64.8% with the standard k=1 drop-in path), 9B at 62.1% GPQA Diamond, 90.8% HumanEval and 93.2% GSM8K. The 9B figure is the k=1 path that llama.cpp actually runs. The 4B headline uses a custom k=8 soft top-k slot path; the official GGUF is k=1, and I could not reproduce k=8 inside the GGUF runtime.

[image 2: recurrent_kv: zero extra parameters — four small memory slots hold the reasoning path for later loops.]

## Test machine and the exact stack

- Ryzen 7 3800X, 8 cores / 16 threads, 24 GB RAM (three 8 GB sticks), RTX 3060 12 GB (11.63 GiB usable), Linux.
- llama.cpp 1.2.0-dev, build 2010 (commit a08d6ab7), CUDA build. Qwen3.5 needs llama.cpp 1.2.0+ for the fused `ssm_beta_alpha` tensors. Older builds either refuse the file or run slowly.
- Server flags: `-c <ctx> -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning on --reasoning-format deepseek --reasoning-budget 512 --spec-type ngram-simple`
- Greedy decoding (temperature 0), the vendor's system prompt ("Think concisely and directly inside `<think>`. Give a clear final answer.").

On the 3060 the build matches the vendor's class of speed. Q4_K_M 4B averaged **93.7 tok/s** decode and **476.6 tok/s** prefill across three coding prompts. The 9B averaged **58.0 tok/s**. IQ3_M reached 107.2 tok/s.

## Speed: what helped, what didn't

| Config | Decode tok/s | Prefill tok/s | Avg wall | Notes |
| --- | ---: | ---: | ---: | --- |
| 4B Q4 f16 KV, no spec | 94.8 | 440.0 | 3.77 s | clean baseline |
| 4B Q4 q8 KV, no spec | 94.2 | 466.8 | 3.86 s | KV quant is free |
| 4B Q4 official stack | 93.7 | 476.6 | 3.87 s | q8 KV + ngram-simple |
| 4B Q4 f16 + ngram | 94.1 | 482.0 | 3.79 s | draft acceptance 19% |
| 4B Q4, budget 512 → 256 | 114.6* | 482.0 | 4.03 s | *normalisation includes drafts; wall was slower |
| 4B Q4, budget 0 (no thinking) | 96.7 | 481.6 | 2.94 s | 21% shorter wall, shallower answers |
| 4B IQ3_M official | 107.2 | 455.9 | 3.47 s | faster, far less accurate |
| 9B Q4 f16, no spec | 58.5 | 377.8 | 6.81 s | baseline |
| 9B Q4 q8 + ngram | 58.0 | 380.1 | 6.91 s | neutral |

Three findings:

1. **8-bit KV cache costs nothing here.** It is the default in my recipe because it saves memory for context.
2. **ngram-simple speculative decoding did almost nothing on these prompts.** Acceptance was 18.9% and throughput was flat. It is free to leave on, but do not expect the official flag stack to double your speed; the gains in real work will depend on repeated code and structured output.
3. **The reasoning budget dial is real.** Setting `--reasoning-budget 0` cuts wall time and does not crash, but lose the internal slots and hard problems get worse. 512 is the right default. The 256 run showed a higher tok/s number only because draft tokens are counted; its wall time was actually 4.03 s vs 3.87 s, so I do not count it as a win.

A simple copy-paste recipe for the 4B on a 12 GB card:

```bash
llama-server -hf SimeronAI/Marlin-4B:Q4_K_M \
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --reasoning-format deepseek --reasoning-budget 512 \
  --spec-type ngram-simple --temp 0 \
  -sys "Think concisely and directly inside <think>. Give a clear final answer."
```

Ollama is one line: `ollama run hf.co/SimeronAI/Marlin-4B --hidethinking`. Use Q4_K_M. The IQ3_M file is smaller and faster on paper, but the coding result below is why I cannot recommend it.

[image 3: speed_4b: 2.6 GB moving at 94 tok/s — the small model outruns a much larger neighbour.]

## 256K context fits on a 12 GB card

This is the most impressive part of the release. Starting llama-server with `-c 262144` and an 8-bit KV cache loaded the 4B inside **8.94 GiB of GPU memory**, including the desktop's ~0.5 GiB. That leaves roughly 2.5 GiB free. I ran a three-fact retrieval test at six sizes; every fact was found, with no misses:

| Prompt tokens | Prefill tok/s | Decode tok/s | Wall | Facts |
| ---: | ---: | ---: | ---: | --- |
| 2,956 | 2,960.4 | 84.8 | 2.89 s | 3/3 |
| 11,192 | 3,317.1 | 81.7 | 5.58 s | 3/3 |
| 22,262 | 3,118.5 | 73.0 | 9.20 s | 3/3 |
| 44,402 | 2,757.4 | 60.9 | 18.91 s | 3/3 |
| 128,129 | 1,875.4 | 36.8 | 73.38 s | 3/3 |
| 236,626 | 1,301.8 | 24.2 | 191.92 s | 3/3 |

Read that last row carefully: **236,626 tokens fit, prefill at 1,302 tok/s, decode at 24.2 tok/s, 3/3 facts, 192 seconds for one request**. That is a real long-document reader on a 12 GB card. It is not a chat budget you will use every turn, but for one-shot retrieval over a big log, contract or codebase it is remarkable. Context size is the true superpower here, more than raw tok/s.

[image 4: context_ladder: six slabs, 2K to 236K — all six rungs retrieved all three facts.]

## Coding: the wall

I ran our 46-problem codebench: original problems with hidden unit tests, one sample, greedy, max 12,000 tokens, 32K context, Q4_K_M unless noted. The same five other models are from this lab's existing runs.

| Model | Codebench pass | Basics | Algorithms | Parsing | Bugfix | Classes | JS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Marlin-4B Q4** | **34.8% (16/46)** | 37.5 | 46.2 | 14.3 | 62.5 | 16.7 | 0.0 |
| **Marlin-9B Q4** | **43.5% (20/46)** | 25.0 | 69.2 | 14.3 | 62.5 | 16.7 | 50.0 |
| **Marlin-4B IQ3_M** | **8.7% (4/46)** | 12.5 | 0.0 | 0.0 | 37.5 | 0.0 | 0.0 |
| Qwen4-35B-A3B (thinking) | 89.1% (41/46) | 87.5 | 84.6 | 100.0 | 100.0 | 66.7 | 100.0 |
| MiniCPM5-Q4 (thinking) | 89.1% (82/92) | 100.0 | 100.0 | 78.6 | 87.5 | 75.0 | 75.0 |
| Nanbeige (thinking) | 69.6% (64/92) | 75.0 | 76.9 | 42.9 | 87.5 | 50.0 | 75.0 |

Marlin-4B passes 16 of 46. The failures are spread across the board: 19 wrong answers, 8 crashes/exceptions, 1 timeout, 2 replies with no code block. The 9B is better — 43.5% — but only by 8.7 points, and it still loses badly to models that run on the same card with a few more gigabytes.

The IQ3_M result deserves its own sentence. At 107 tok/s it is the fastest configuration I measured, and on code it scored **4 out of 46** (8.7%): 18 crashes, 17 wrong answers, 6 no-code replies. If you take one thing from this article: **do not run the 2 GB file for code**. The 2.6 GB Q4_K_M is the floor.

Why does this clash with the vendor's 84–91% HumanEval? HumanEval is a narrow, well-known function-completion set; our 46 problems include parsing, stateful classes, bug fixes and JavaScript, with hidden tests and short greedy replies. A model tuned to emit very short answers gets punished as soon as the task needs a state machine or a careful edge case. The speed and the coding score are both real; they are just measuring different things.

[image 5: codebench: 46 small blocks — Marlin-4B lights 16, the 9B lights 20.]

## Agentic and tool calling: much better

The 50-case tool suite tests choosing the right tool, exact arguments, parallel calls, refusing when no tool fits, and using a tool result in the answer. Same model configs:

| Model | Tool cases | Simple | Choose | Args | Parallel | None | Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Marlin-4B Q4** | **86.0% (43/50)** | 66.7 | 100.0 | 100.0 | 83.3 | 100.0 | 80.0 |
| **Marlin-9B Q4** | **92.0% (46/50)** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 85.0 |
| **Marlin-4B IQ3_M** | **60.0% (30/50)** | — | — | — | — | — | — |
| Qwen4-35B-A3B (thinking) | 98.0% (49/50) | — | — | — | — | — | — |

This is where Marlin makes sense. A 2.6 GB 4B model that picks the right function and builds the right JSON arguments 43 times out of 50 is useful for routing, extraction, small agents and cheap local tool layers. The 9B hits **92%**, which is genuinely close to much bigger models. The failures on the 4B are mostly no-call replies on translation/SQL and a few wrong-tool or missing-argument cases; the 9B fixes most of them.

[image 6: agentic_tools: six arms, six tools — one green path for the right call.]

## Where the speed came from and what I did not test

The practical optimisation stack on this card is small: **Flash Attention on, Q4_K_M, 8-bit KV cache, 512-token reasoning budget, ngram-simple drafting, all layers on the GPU**. That is the recipe above. Beyond that, a 2.6 GB dense model leaves little to squeeze: q8 KV is free, speculative ngram was neutral on mixed prompts, and the context window is the only place where the 12 GB card starts to feel the weight (decode drops from 85 tok/s at 3K to 24 tok/s at 236K).

What I did not test: the vendor's custom `k=8` slot path, which needs the `simeronAI/marlin` runtime rather than a GGUF; image/PDF input (the model is text-only); and batching many concurrent requests. The B>1 story is still open, but at 94 tok/s single-stream the 3060 is already fast enough that batching matters less for a personal local model.

[image 7: budget_dial: a bounded reasoning budget — 512 slots is the default, zero makes it shallower and faster.]

## The honest limits

- **Coding is weak.** 34.8% on 4B and 43.5% on 9B against 89.1% for a 35B thinking model on the same card. If your work is code, Marlin is not the daily driver yet.
- **IQ3_M is not a quality-preserving quant** on this model. It buys 13 tok/s and loses 26 codebench points.
- **The 4B headline is k=8.** Standard GGUF is k=1 and scores lower; the 64.8% vendor drop-in mean is the right reference, not 66.0%.
- **Long context is slow at the top.** 236K tokens worked 3/3, but one request took 192 seconds. Use it as a retrieval engine, not a chat window.
- **9B reasons less than 4B.** On the speed prompts the 9B produced no `<think>` text at all; the 4B did. That appears to be how the 9B was trained, not a parsing bug.
- **Small ecosystem.** One day old at the time of testing; tooling is llama.cpp/Ollama/LM Studio/vLLM, and the custom slot runtime is a separate project.

[image 8: limits: the coding wall — a narrow gap the 4B cannot fit through.]

## Bottom line

Marlin-4B is a brilliant **2.6 GB speed-and-context model**: **94 tok/s**, **256K context on a 12 GB 3060**, **86% tool accuracy**, and a short-reply style that makes agent loops feel instant. The 9B is the better model when you can spend 5.3 GB: **92% tools**, **43.5% codebench**. Neither is a coding replacement for a larger thinking model — and the IQ3_M file is a trap for anything beyond raw speed.

If you want the full data, scripts and the exact llama.cpp command, they are in the repo: [github.com/1313hati/marlin-3060](https://github.com/1313hati/marlin-3060). Marlin is Apache 2.0; the model is from SimeronAI; the numbers here are from one RTX 3060, one afternoon, and the same 46 codebench problems I use for every model.

*Tested by Valentyn — 30 December 2026.*
