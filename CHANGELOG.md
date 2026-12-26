# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions: [Semantic Versioning](https://semver.org/).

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
