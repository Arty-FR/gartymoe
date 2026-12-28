# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions: [Semantic Versioning](https://semver.org/).

## [0.1.15] - 2026-12-28

### Added
- "Open with Windows", in the "Remote" tab: GartyMoE opens in the task bar when the Windows session opens, ready for the remote control. Off by default. The uninstaller removes it.
- "Remote" tab: a PC of the local network, even without a graphics card, controls GartyMoE on another one. It shows the model, the speed, the context, the memory, the load and the temperature of the cards, and the experts that light up. It starts a model that was already tuned there, and stops it. The two PCs are paired once with a code of 6 digits. Off by default. The orders are signed, the exchanges are not encrypted: trusted local network only.
- Remote control through a VPN: "Also allow my VPN" opens the firewall of Windows to the private addresses that a VPN gives to its devices, for the ports of GartyMoE only. Off by default. The tab shows the address to write on the other PC.
- Dense models, which have no experts. GartyMoE splits the layers between the GPUs, reduces the batch before a layer goes to the system memory, finds the largest context that keeps the whole model on the GPUs, and measures. Compared with llama.cpp on one model only, Qwen3.8 27B (`qwen35`): the generation is 2.0 times faster with a context of 172,032 tokens, mostly because MTP is turned on. The settings of MoE models do not change.
- A package for Linux, one AppImage file: it copies GartyMoE into the folder of the user at the first start and adds it to the menu, with an entry to uninstall it. Compiled on Ubuntu 22.04 with CUDA 12.8.
- Linux: the server opens in the terminal of the user. Without a terminal, the application has a button to stop it.
- An installer for Windows, `packaging/gartymoe.iss`: Start menu, no administrator rights, removal from the Windows settings. The portable archive stays available, and both are updated with the `Versions...` button.
- Without an NVIDIA driver, the application says so when it opens, instead of after the choice of a model.
- Vision-only and embedding files are refused with an explanation.

### Fixed
- The files of a tuned configuration no longer have the same name for two models: a known result could start the model that was tuned last. Results of the older versions are checked, and measured again if their files belong to another model.
- On a small screen, the column of the settings can be scrolled: its last fields were hidden.
- When all the contexts have the same speed but for the noise of the measures, the cursor now chooses a larger context.

## [0.1.11] - 2026-12-28

### Added
- "Local network" works without any other setting: GartyMoE adds the rule of the Windows firewall, only for the chosen port and the devices of the local network. Windows asks for an authorization the first time, and again if the port changes.
- The port of the server can be chosen, and stays the same afterwards.
- "Ask for a key" can be turned off for the local network: every device of the network can then use the model. The key stays on by default.
- Long prompts are read much faster: 1.7 times with Qwen4 and 1.9 times with Gemma 4 for 16,384 tokens, 2.4 times with a context of one million tokens. The application uses the largest batch that fits (512, 256, 128 or 32 tokens). The generation on short questions is a little slower, 2 to 7 %.
- The optimization measures the reading of a long text, shows it, and takes it into account to compare settings.
- Windows: "Start the server and observe" opens the window of the server too, as the other button does. Closing it stops the server.

### Fixed
- An update of the application no longer loses the results of the optimization when the engine is the same.
- Qwen4: with a context filled with about 12,000 tokens or more, the same question at temperature 0 could give different answers. The selected parts of the context are now always read in the same order.
- MTP: the first token of a new prompt no longer uses the end of the previous request, which could change the rounding of the next answer. This comes from llama.cpp.

## [0.1.5] - 2026-12-26

### Added
- Two more architectures: `nemotron_h_moe` (Nemotron 3 Nano) and `granitehybrid` (Granite 4.0 H). Calculations checked on small generated models, memory and placement on the headers of the real files; the real models have not been run, so neither their speed nor their answers were checked.

### Fixed
- An old MoE file with one tensor for each expert (Mixtral files of early 2024) was called a dense model. The message now says that the file is too old, for llama.cpp too.

## [0.1.4] - 2026-12-26

### Fixed
- Gemma 4: the application accepted the model, then the engine refused it ("unsupported expert tier tensor"). The converted files have one scale per expert, now applied.

### Added
- Gemma 4 26B A4B measured with the real model: speed, long prompt and probabilities of the tokens, see `benchmarks/README.md`.

## [0.1.3] - 2026-12-26

### Added
- "Who can use the server": this PC only, as before, or the local network, for an agent on another machine. On the network the server asks for a key, made by the application and kept for the next starts. The window shows the address and the key.

### Changed
- The server gives a short name of the model to other programs instead of the path of its file.
- The addresses and keys of an opened launcher are no longer used: the choice in the window decides.

### Fixed
- "Start the server and observe" and the tools of the other tabs did not use the context and the settings chosen by the optimization: the engine reserved the largest context of the model and stopped for lack of memory. The observed server also follows the choice of who can use it.
- When the graphics cards do not have enough memory, the message says so.

## [0.1.1] - 2026-12-26

### Added
- A large banner says what runs now: the step of the optimization with a progress bar and the elapsed time, then whether the server is starting, ready, stopped or did not start. When it is ready, buttons open its page and copy its address.

### Changed
- The buttons that cannot work during a task are gray, and the button of the optimization stays visible in a small window.
- A second server or an optimization is refused while a server started by the application still runs.

## [0.1.0] - 2026-12-26

First public version, experimental.

### Added
- Application for Windows: model, use and goal, then an automatic search with real measurements and a chart of speed against context.
- Placement of each expert of a MoE model on several NVIDIA GPUs and in system memory, from the experts that are really used.
- Memory computed by the engine before loading, including split GGUF files.
- Optional learning from the sessions of the user, on the machine only: direct recording, or import of Hermes, OpenAI and ShareGPT histories.
- Experimental support of one remote GPU through the RPC server of llama.cpp, for the `qwen4exp` architecture.
- Interface and command line in English and French.
- Several versions side by side, with a return to an older one.
