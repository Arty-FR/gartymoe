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

## Limits

- One machine and one model. The gain depends on the GPUs, the PCIe links, the memory and the model.
- Between two series of the same configuration, the speed varied by up to 9 %.
- Short prompts in a large reserved context. In a separate test, 450,000 tokens really filled gave 25 t/s, and reading them took 83 minutes.
- GartyMoE does not generate the same text as llama.cpp here, because some experts move between GPU and processor, which round differently.
- The placement was made from five general activities. A use that is very different from them can be slower.

## Run it

Start a server on port 8081, then:

```
python benchmarks/bench.py --label mine
python benchmarks/bench.py --compare benchmarks/results/a.json benchmarks/results/b.json
```
