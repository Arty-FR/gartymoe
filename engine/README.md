# GartyMoE Engine

[llama.cpp](https://github.com/ggml-org/llama.cpp) at the revision in `UPSTREAM`, with the patch of `patches/`. The packages for Windows and Linux contain it already compiled.

The patch only adds options, all off by default, and one small fix: the MTP module starts a new prompt from zero instead of the end of the previous request. Without these variables, the engine otherwise behaves like llama.cpp. On the development machine, the tokens were identical.

## Build

Needed: Git, CMake (4.4 was used), a C++17 compiler (Visual Studio 2022 Build Tools on Windows), CUDA Toolkit 13.0 for GeForce GTX 16, RTX 20 and newer, or 12.8 to add GTX 10 (used for the Linux package).

```
powershell -ExecutionPolicy Bypass -File engine/build.ps1      # Windows
sh engine/build.sh                                            # Linux, tried on Ubuntu 22.04 only
```

The script downloads llama.cpp and its web page (fixed version, checked with SHA-256), applies the patch and compiles in `engine/llama.cpp/build`. The application finds the result by itself. The CUDA part takes from 20 minutes to more than one hour.

## Variables

| Variable | |
|---|---|
| `LLAMA_EXPERT_PLACEMENT=<file>` | device of each expert, see below |
| `LLAMA_EXPERT_PARALLEL=0` or `1` | groups of experts of a layer at the same time (default: 1 with a placement) |
| `LLAMA_EXPERT_PARTIAL_SUM=1` | each device sends one sum instead of one output per expert |
| `GGML_SCHED_ASYNC_COPIES=1` | copies between GPUs are queued without blocking the processor |
| `LLAMA_QSA_GATHER=<n>`, `LLAMA_KPOOL_CHUNK=<n>` | `qwen4exp`: less compute memory for a large context |
| `LLAMA_QSA_CHUNK=<n>` | `qwen4exp`: attention computed n tokens at a time, so that a large `-ub` needs little compute memory |
| `LLAMA_EXPERT_TRACE=<file or folder>` | numbers of the experts used, never the text |
| `LLAMA_EXPERT_TRACE_EVERY=<n>` | one pass out of n |
| `LLAMA_EXPERT_STATS=<file>` | time and waits of each pass, CSV |

To read long prompts fast: a large `-ub` with `--op-offload`, the default of llama.cpp. A GPU then computes and sums the experts of the system memory for the batches of 32 tokens or more, and the processor keeps them for the generation.

`LLAMA_EXPERT_TIERS` and the variables that start with `LLAMA_EXPERT_TIER` or `LLAMA_EXPERT_RPC` belong to an older format and will be removed.

## Placement file

```
moe-placement,1
model,<architecture>,<layers>,<experts>
devices,CUDA0,CUDA1,CPU
layer,0,<index of the device of expert 0>,<expert 1>,...
```

One `layer` line per main layer. The line of a layer without experts has no effect. The weights are not converted.

## Architectures

`llm_arch_supports_expert_placement()` lists the accepted ones. Each keeps its logits (NMSE below 1e-5) with the experts spread over two GPUs and the processor, on small random models:

```
test-llama-archs --expert-placement
```

Only `qwen4exp` and `gemma4` were run with a real model. Experts on a remote GPU work with `qwen4exp` only.

An expert computed by the processor does not round like on a GPU, so the generated text can differ. The difference of the logits was the same as with another micro-batch size.

## Change the patch

```
cd engine/llama.cpp
git diff --binary $(cat ../UPSTREAM) > ../patches/0001-gartymoe-engine.patch
```

To follow llama.cpp: change `UPSTREAM`, run the script, solve the conflicts, run the tests above, measure the speed again, then make the patch.
