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

Reading a prompt of 16,384 tokens, one trial each: GartyMoE 404 t/s, llama.cpp 763 t/s with `-ub 512` and 128 t/s with `-ub 32`. The generation that follows: 46.8, 31.8 and 33.9 t/s. For a long new prompt and a short answer, llama.cpp with `-ub 512` is faster.

Probabilities of the next token on 300 positions of five conversations, against llama.cpp with `-ub 32`: mean KL divergence 0.0013 for GartyMoE, 0.0014 for llama.cpp with `-ub 16` and 0.0012 with `-ub 512`. The same first token in 99.3 % of the positions for all three.

## Limits

- One machine and two models. The gain depends on the GPUs, the PCIe links, the memory and the model.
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
