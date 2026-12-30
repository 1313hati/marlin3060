# Marlin-4B and Marlin-9B on one RTX 3060 12 GB

**Result:** Marlin-4B runs **94 tok/s** and holds **256K context** on a 12 GB RTX 3060, scores **86%** on a 50-case tool-calling set — and only **34.8%** on a 46-problem coding benchmark. Marlin-9B scores **92%** tools and **43.5%** code. The smaller IQ3_M file is faster and much worse: **8.7%** code.

- Article: [article.md](article.md) · X article: https://x.com/1101hati/article/2138205802846449685
- Model: [SimeronAI/Marlin-4B](https://huggingface.co/SimeronAI/Marlin-4B), [SimeronAI/Marlin-9B](https://huggingface.co/SimeronAI/Marlin-9B) (Apache 2.0, released 29 Dec 2026)
- Hardware: Ryzen 7 3800X, 24 GB RAM, RTX 3060 12 GB (11.63 GiB usable)
- Runtime: llama.cpp 1.2.0-dev build 2010 (commit a08d6ab7), CUDA

## Recipe (copy this)

```bash
llama-server -hf SimeronAI/Marlin-4B:Q4_K_M \
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --reasoning-format deepseek --reasoning-budget 512 \
  --spec-type ngram-simple --temp 0 \
  -sys "Think concisely and directly inside <think>. Give a clear final answer."
```

- **Use Q4_K_M (2.6 GB) or higher.** IQ3_M (2.0 GB) collapses on code: 4/46 (8.7%) vs 16/46 (34.8%).
- **Keep `--reasoning-budget 512`.** Budget 0 is ~21% faster on wall time but shallow; budget 256 was not actually faster in wall time.
- **8-bit KV cache is free** (94.2 vs 94.8 tok/s without it) and leaves room for long context.
- **ngram-simple drafting gave no speedup on mixed prompts** (18.9% draft acceptance, 93.7 vs 94.2 tok/s). Keep it, don't count on it.
- **256K context:** start with `-c 262144`; the 4B loads at **8.94 GiB GPU used** (q8 KV, 4B Q4). 236,626 prompt tokens ran 3/3 fact retrieval at 1,302 tok/s prefill and 24.2 tok/s decode, 192 s wall.
- **9B:** same flags, 5.3 GB Q4_K_M, **58.0 tok/s** decode. No `<think>` output on most prompts.
- Ollama: `ollama run hf.co/SimeronAI/Marlin-4B --hidethinking`; `ollama run hf.co/SimeronAI/Marlin-9B --hidethinking`.

## Measured results

### Speed (3 prompts, 768 max tokens, greedy, ctx 16K)

| Config | Decode tok/s | Prefill tok/s | Avg wall |
| --- | ---: | ---: | ---: |
| 4B Q4 f16 KV, no spec | 94.8 | 440.0 | 3.77 s |
| 4B Q4 q8 KV + ngram-simple (recipe) | 93.7 | 476.6 | 3.87 s |
| 4B Q4 f16 KV + ngram-simple | 94.1 | 482.0 | 3.79 s |
| 4B Q4, reasoning budget 0 | 96.7 | 481.6 | 2.94 s |
| 4B IQ3_M, recipe | 107.2 | 455.9 | 3.47 s |
| 9B Q4 f16 KV, no spec | 58.5 | 377.8 | 6.81 s |
| 9B Q4 recipe | 58.0 | 380.1 | 6.91 s |

### Context ladder (4B Q4, ctx 262144, q8 KV, recipe)

| Prompt tokens | Prefill tok/s | Decode tok/s | Wall | Facts |
| ---: | ---: | ---: | ---: | --- |
| 2,956 | 2,960.4 | 84.8 | 2.89 s | 3/3 |
| 11,192 | 3,317.1 | 81.7 | 5.58 s | 3/3 |
| 22,262 | 3,118.5 | 73.0 | 9.20 s | 3/3 |
| 44,402 | 2,757.4 | 60.9 | 18.91 s | 3/3 |
| 128,129 | 1,875.4 | 36.8 | 73.38 s | 3/3 |
| 236,626 | 1,301.8 | 24.2 | 191.92 s | 3/3 |

### Coding — own 46-problem codebench, 1 sample, greedy, max 12,000 tokens

| Model | Pass | Basics | Algorithms | Parsing | Bugfix | Classes | JS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marlin-4B Q4 | **34.8%** (16/46) | 37.5 | 46.2 | 14.3 | 62.5 | 16.7 | 0.0 |
| Marlin-9B Q4 | **43.5%** (20/46) | 25.0 | 69.2 | 14.3 | 62.5 | 16.7 | 50.0 |
| Marlin-4B IQ3_M | **8.7%** (4/46) | 12.5 | 0.0 | 0.0 | 37.5 | 0.0 | 0.0 |
| Qwen4-35B-A3B (thinking) | 89.1% (41/46) | 87.5 | 84.6 | 100.0 | 100.0 | 66.7 | 100.0 |
| MiniCPM5-Q4 (thinking) | 89.1% (82/92) | 100.0 | 100.0 | 78.6 | 87.5 | 75.0 | 75.0 |
| Nanbeige (thinking) | 69.6% (64/92) | 75.0 | 76.9 | 42.9 | 87.5 | 50.0 | 75.0 |

Failures (4B Q4): 19 wrong answers, 8 crashes, 1 timeout, 2 no code. (9B Q4): 14 wrong, 10 crashes, 1 timeout, 1 no code. (4B IQ3): 17 wrong, 18 crashes, 1 timeout, 6 no code.

### Tool calling / agentic — own 50-case suite

| Model | Score | Simple | Choose | Args | Parallel | None | Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marlin-4B Q4 | **86.0%** (43/50) | 66.7 | 100.0 | 100.0 | 83.3 | 100.0 | 80.0 |
| Marlin-9B Q4 | **92.0%** (46/50) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 85.0 |
| Marlin-4B IQ3_M | **60.0%** (30/50) | — | — | — | — | — | — |
| Qwen4-35B-A3B (thinking) | 98.0% (49/50) | — | — | — | — | — | — |

## What is in this folder

- `article.md` — full article
- `photos/` — generated artwork; `cards/`, `plates/` — rendered plates
- `scripts/` — speed and context probes, `srvctl.sh` server launcher, `run_tests.sh` evaluation runner, `probe.py`, `context_probe.py`, `gen_art.py`, `make_blocks.py`
- `data/` — raw JSON results: speed probes, context ladder, load configs
- `images` from codebench/evalkit live in this lab's `research-tools` results; summary in `data/results_summary.json`

License: Apache 2.0 model; my scripts and article are MIT. Tested by Valentyn, 30 December 2026.
