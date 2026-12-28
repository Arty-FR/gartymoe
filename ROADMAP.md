# Roadmap

No dates. Something is added only if a measurement shows that it helps.

**Next**
- Validation of the Linux package on real PCs: Ubuntu, Debian, Arch, with a GPU and a real model.
- Remote control: start an optimization from the other PC.
- Speed measured with more MoE models than `qwen4exp` and `gemma4`.
- Faster reading of long prompts when experts stay in system memory.
- MTP of models that keep it in a separate file, such as Gemma 4.
- Signed files.

**Later**
- Profiles by project or type of session.
- Fallback engine for machines without a recent NVIDIA GPU.

**On hold, until real sessions show a gain**
- Moving experts while the server runs, between requests, or when the activity changes.
