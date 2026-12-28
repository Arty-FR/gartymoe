# Benchmarks

Measured on 2026-12-26 with the engine of version 0.1.0. A new server for each series, the configurations alternated, temperature 0, five prompts of `prompts.json`, 512 tokens each. Mean time of one pass (one evaluation of the main model, with its MTP drafts) and total speed of the series:

| Context | Configuration | Series | ms per pass | tokens/s |
|---:|---|---:|---|---|
| 393,216 | GartyMoE | 3 | 31.8, 32.1, 32.5 | 76.0, 75.2, 74.2 |
| 393,216 | llama.cpp, tuned by hand | 2 | 40.6, 40.4 | 51.8, 52.0 |
| 393,216 | llama.cpp, `--load-mode none` | 2 | 50.5, 50.7 | 45.4, 45.3 |
| 393,216 | llama.cpp, default settings | 1 | 63.8 | 35.5 |
| 1,048,576 | GartyMoE | 2 | 59.7, 56.3 | 36.2, 38.4 |
| 1,048,576 | llama.cpp, tuned by hand | 2 | 110.3, 109.7 | 19.3, 19.4 |

All with `-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --flash-attn on --parallel 1 --spec-type draft-mtp --spec-draft-n-max 2` and the automatic `--fit` of llama.cpp for the second group.

- **Tuned by hand:** `--load-mode none -b 2048 -ub 32 -t 4 --spec-draft-n-ubatch 32 --fit-target 512`. It is the best of the three settings tried, not the result of an exhaustive search: a better one may exist.
- **Default settings:** the free system memory fell to zero during the series, which makes it slower. Do not use this line to claim a gain.
- **llama.cpp** is the engine of GartyMoE without any of its options, not a separate build.

## Gemma 4 26B A4B

Measured on 2026-12-26 with the engine of version 0.1.4, same method, Q8_0 file of Unsloth, context 262,144, no MTP (`gemma4` keeps it in a separate file, not supported).

| Configuration | Series | ms per pass (median) | tokens/s |
|---|---:|---|---|
| GartyMoE | 3 | 19.0, 18.9, 19.6 | 51.8, 51.9, 50.2 |
| llama.cpp, tuned by hand | 3 | 26.4, 26.5, 30.8 | 37.9, 37.6, 33.1 |

The third series of llama.cpp is slower for an unknown reason; the README uses the median of the series. Tuned by hand: `--load-mode none -b 2048 -ub 32 -t 4 --fit-target 512`, the best of four settings tried for the generation.

Reading a prompt of 16,384 tokens, one trial each: GartyMoE 404 t/s, llama.cpp 763 t/s with `-ub 512` and 128 t/s with `-ub 32`. The generation that follows: 46.8, 31.8 and 33.9 t/s. These numbers are older than the fast reading of version 0.1.11, below.

Probabilities of the next token on 300 positions of five conversations, against llama.cpp with `-ub 32`: mean KL divergence 0.0013 for GartyMoE, 0.0014 for llama.cpp with `-ub 16` and 0.0012 with `-ub 512`. The same first token in 99.3 % of the positions for all three.

## Reading of long prompts

Measured on 2026-12-27 with the engine of version 0.1.11. Four configurations one after the other, three rounds, a new server each time. Median, with the lowest and the highest. The generation is the 192 tokens that follow the prompt.

| Model, context | Configuration | 2,048 tokens | 16,384 tokens | then ms per pass |
|---|---|---:|---:|---:|
| Qwen4, 393,216 | GartyMoE | 492 (358 to 603) | 669 (666 to 735) | 34.4 |
| Qwen4, 393,216 | llama.cpp, `-ub 512` | 410 (385 to 413) | 620 (605 to 625) | 53.0 |
| Gemma 4, 262,144 | GartyMoE | 656 (647 to 674) | 770 (752 to 776) | 20.1 |
| Gemma 4, 262,144 | llama.cpp, `-ub 512` | 560 (557 to 567) | 793 (785 to 806) | 31.4 |

With a context really filled, Qwen4 and a context of 131,072 tokens: 126,976 tokens read at 472 t/s on average, then 41.8 ms per pass, one trial. The memory of the GPUs stays the same from the first token to the last.

In three alternated rounds with Qwen4 only, the old settings (`-ub 32`) read 16,384 tokens at 403 t/s and the new ones at 737 t/s, 32.7 and 32.4 ms per pass after it. With Gemma 4: 416 and 757 t/s.

The cost, on the five short prompts and three alternated rounds: 30.8 to 31.4 ms per pass at 393,216 tokens; 39.5 to 36.8 t/s at 1,048,576 tokens, where the reading goes from 135 to 321 t/s (one trial each). More experts are in system memory, because a large batch needs more compute memory.

Probabilities of the next token on 96 positions after 24,576 tokens, Qwen4, against llama.cpp with `-ub 512`: mean KL divergence 0.0007 for GartyMoE, 0.0030 for llama.cpp with `-ub 256`. The same first token in all the positions.

## Dense model (since 0.1.12)

Qwen3.8 27B (`qwen35`, 64 layers and one MTP layer) in Q4_K_M, KV cache in Q8_0. Measured on 2026-12-28, five prompts, 192 tokens generated for each, a new server each time. llama.cpp only got the context and the types of the cache, the rest is automatic: it does not turn MTP on.

| Context | | Generation, t/s | Reading of about 4,000 tokens, t/s |
|---:|---|---:|---:|
| 172,032 | llama.cpp, automatic | 16.9, 16.9 | 745, 746 |
| 172,032 | GartyMoE (45 and 20 layers, `-ub 128`, MTP 3) | 33.5, 33.5 | 907, 921 |

What the search of GartyMoE measured on the same day, two rounds of the prompts:

| Context | Settings | Generation, t/s | Reading, t/s |
|---:|---|---:|---:|
| 32,768 | `-ub 512`, MTP 3 | 35.2 | 857 |
| 131,072 | `-ub 512`, MTP 3 | 34.4 | 869 |
| 131,072 | `-ub 512`, without MTP | 19.5 | 1026 |
| 262,144 | 16 layers in system memory, 4 threads | 9.3 | 454 |
| 262,144 | the same, 8 threads (one round) | 11.5 | 462 |

With 154,713 tokens really in the context of 172,032: reading at 519 t/s, generation at 15.8 t/s, and the memory of the GPUs does not grow.

172,032 is the largest context that keeps the whole model on the two GPUs with the usual margin. Most of the gain comes from MTP; the gain without it was not measured at the same context. The quality of the answers with the cache in Q8_0 was not compared with F16.

## Limits

- One machine, two MoE models and one dense model. The gain depends on the GPUs, the PCIe links, the memory and the model.
- Between two series of the same configuration, the speed varied by up to 13 %.
- Short prompts in a large reserved context. In a separate test, 450,000 tokens really filled gave 25 t/s, and reading them took 83 minutes.
- GartyMoE does not generate the same text as llama.cpp here, because some experts move between GPU and processor, which round differently.
- The placement was made from five general activities. A use that is very different from them can be slower.

## Run it

Start a server on port 8081, then:

```
python benchmarks/bench.py --label mine
python benchmarks/bench.py --compare benchmarks/results/a.json benchmarks/results/b.json
```
