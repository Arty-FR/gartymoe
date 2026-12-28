# GartyMoE

**Smarter expert placement. Faster local AI.** · [Français](README.fr.md)

GartyMoE runs large Mixture-of-Experts models on the GPUs you already have. It observes which experts your work really uses, puts them on the fastest devices, leaves the others in system memory, and measures the result on your machine.

The router, the quantization, the context and the number of experts per token are never changed.

> **Experimental, version 0.1.15.** Windows, and a first package for Linux. Speed was measured on one machine with two MoE models and one dense model.

## What it does

1. Choose a GGUF model (any part of a split model), your uses and a goal between speed and context.
2. GartyMoE computes the memory, records the experts that are used, then starts the server with a few settings and measures them.
3. A chart shows the best compromises. One click starts the server, with an OpenAI compatible API and the llama.cpp web page, or saves a `.bat` file.

The interface is in English or French: it follows the language of the system, and a button changes it.

It can also learn from your own sessions, on your machine only and only if you ask for it.

## Results

RTX 5060 Ti 16 GB, RTX 3060 12 GB (PCIe 3.0 x2), Ryzen 7 5800X, 32 GB of RAM, Windows 11. Five short prompts of 512 generated tokens, absent from the profiling.

**Qwen4 35B A3B** (`qwen4exp`) in IQ4_XS, KV cache in Q8_0, MTP with 2 tokens:

| Context | | llama.cpp, tuned by hand | GartyMoE | Time per pass |
|---:|---|---:|---:|---:|
| 393,216 | speed | 51.9 t/s | **75.1 t/s** | |
| | one pass | 40.5 ms | **32.1 ms** | **1.26x faster** |
| 1,048,576 | speed | 19.3 t/s | **37.3 t/s** | |
| | one pass | 110.0 ms | **58.0 ms** | **1.90x faster** |

**Gemma 4 26B A4B** (`gemma4`) in Q8_0, KV cache in Q8_0, no MTP:

| Context | llama.cpp, tuned by hand | GartyMoE | |
|---:|---:|---:|---:|
| 262,144 | 37.6 t/s | **51.8 t/s** | **1.38x faster** |

**Dense model, Qwen3.8 27B** (`qwen35`) in Q4_K_M, KV cache in Q8_0, context of 172,032 tokens, median of two alternated series:

| | llama.cpp, automatic | GartyMoE | |
|---|---:|---:|---:|
| Generation | 16.9 t/s | **33.5 t/s** | **2.0x faster** |
| Reading of about 4,000 tokens | 746 t/s | **914 t/s** | 1.2x faster |

Most of the gain comes from the MTP module of this model, which llama.cpp does not turn on by itself. A dense model without MTP will gain less, and maybe nothing.

**Reading a prompt of 16,384 tokens** (since 0.1.11; median of three alternated series):

| | GartyMoE 0.1.5 | GartyMoE 0.1.11 | llama.cpp, set to read fast |
|---|---:|---:|---:|
| Qwen4, context 393,216 | 403 t/s | **669 t/s** | 620 t/s |
| Gemma 4, context 262,144 | 416 t/s | **770 t/s** | 793 t/s |
| Generation that follows, Qwen4 | 69.5 t/s | 62.5 t/s | 50.8 t/s |
| Generation that follows, Gemma 4 | 48.4 t/s | 49.4 t/s | 31.7 t/s |

The 0.1.5 column comes from other series of the same day. The fast reading costs a little on short questions: the generation was about 2 % slower at 393,216 tokens and 7 % at 1,048,576. The two first tables were measured before it.

With MTP, the time per pass is the fair comparison: the texts differ, so MTP does not accept the same number of tokens. The context is reserved but not filled; a full context is slower for both. "llama.cpp" is the same program without the options of GartyMoE. Method, other settings and limits: [benchmarks/README.md](benchmarks/README.md).

## Install

### Windows

Windows 10 or 11 (64-bit), an NVIDIA GeForce GTX 16, RTX 20 or newer, driver 580 or newer, a processor with AVX2.

**Installer:** download the file that ends with `-setup.exe` from the [Releases page](../../releases) and start it. It needs no administrator rights and adds GartyMoE to the Start menu.

**Portable version:** download the `.zip` archive, extract **all** of it, for example to `D:\GartyMoE`, then start `GartyMoE.exe`.

The SHA-256 of both files is on the same page.

Nothing to compile, and neither Python nor CUDA to install. The files are not signed: Windows can show a warning. To remove GartyMoE, use the Windows settings if you installed it: it asks before it deletes your profiles and results. For the portable version, delete its folder, and `%LOCALAPPDATA%\GartyMoE` for your profiles and results. Your models are never deleted.

### Linux

Ubuntu 22.04, Debian 12 or newer (64-bit, glibc 2.35), an NVIDIA GeForce GTX 10 or newer, driver 570 or newer, a processor with AVX2.

Download the `.AppImage` file from the [Releases page](../../releases), allow it to run in its properties (or `chmod +x`), then open it. The first time, it copies GartyMoE into `~/.local/share/gartymoe-app` and adds it to the menu: the AppImage can then be deleted. To update, open the new AppImage. To remove GartyMoE, right-click it in the menu, "Uninstall GartyMoE", or run `~/.local/share/gartymoe-app/gartymoe remove`.

If it does not open, start it from a terminal with `--appimage-extract-and-run`: some systems have no FUSE.

### Sources

`pip install .`, compile the engine ([engine/README.md](engine/README.md)), then `gartymoe ui`. `gartymoe --help` lists the commands.

## Models

| | |
|---|---|
| Measured with a real model | `qwen4exp`, `gemma4` (without MTP) |
| Calculations checked on small generated models, speed not measured | 71 other MoE architectures, among them `qwen3moe`, `deepseek2`, `glm4moe`, `gpt-oss`, `llama4`, `nemotron_h_moe` |
| Dense models, without experts | all the ones that llama.cpp reads; only `qwen35` and `llama` were tried |
| Refused with an explanation | other MoE architectures, vision-only and embedding models |

GartyMoE helps when the model does not fit entirely on one GPU. If it does, use llama.cpp directly.

A dense model uses all its parts for every token: there is no expert to place. GartyMoE then chooses the number of layers on each GPU, the micro-batch size and the number of MTP tokens, and measures. The observation and the learning are not used.

## Another PC as a remote control

On the PC with the graphics cards, open the "Remote" tab and check "Allow the control of this PC": a code appears. On the other PC, Windows or Linux, with or without a graphics card, click "Search my network" in the same tab and type the code. Once is enough. You can then watch the PC, see the experts light up, start a model that was already tuned there, and stop it. GartyMoE must stay open on the first PC: check "Open with Windows" to open it in the task bar as soon as your Windows session opens. Through a VPN to your home, also check "Also allow my VPN" there, and write the address of the first PC instead of searching.

A paired PC can do nothing else: it chooses in the list and never sends a path or a command. Its orders are signed, but the exchanges are not encrypted: trusted local network only.

## Limits

- A placement made for one use can be slower for another one.
- An expert computed by the processor rounds differently from a GPU: the generated text can differ. The difference was the same as with another micro-batch size.
- A very large context needs a lot of system memory: about 17 GiB for one million tokens with the model above.
- An agent on another machine: choose "Local network" before starting the server, then give the agent the address and the key shown in the window. The key can be turned off: every device of the network can then use the model. The first time, Windows asks to authorize a rule of its firewall named `GartyMoE`: only this port, only the local network, only on a network marked as private. Delete this rule if you remove GartyMoE. Not encrypted: trusted local network only.
- A remote GPU (RPC) works with `qwen4exp` only, and its protocol is not encrypted: trusted local network only.
- Linux: the application was opened in WSL and on a real PC with Arch Linux, without a graphics card, as the remote control of a Windows PC. The engine has never run there with a graphics card.
- Nothing was run with a GPU that is not from NVIDIA.

## Privacy

GartyMoE sends nothing over the internet. Only a remote GPU or another PC that you pair receives data, on your local network. Learning is off by default, reads the files that you choose, never runs a tool of an imported session, and keeps only numbers of experts, never the text. See [SECURITY.md](SECURITY.md).

## Credits

The engine is [llama.cpp](https://github.com/ggml-org/llama.cpp) with a patch. GartyMoE is an independent project, not endorsed by ggml-org. MIT License, other licenses in [THIRD-PARTY.md](THIRD-PARTY.md).
