# Third-party software

GartyMoE is distributed under the MIT License (`LICENSE`). It uses the software below. The full texts are in `licenses/`, and in `versions/<version>/licenses/` of the packages.

| Software | Use | License |
|---|---|---|
| [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) | inference engine, modified by the patch in `engine/patches/` | MIT |
| llama-ui | web page of the server, built by the llama.cpp project, unmodified | MIT |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | in the engine | MIT |
| [JSON for Modern C++](https://github.com/nlohmann/json) | in the engine | MIT |
| [subprocess.h](https://github.com/sheredom/subprocess.h) | in the engine | public domain |
| [stb_image](https://github.com/nothings/stb), [miniaudio](https://miniaud.io) | in the `mtmd` library of the engine | MIT, MIT No Attribution |
| xxHash, sha256, sha1, rotate-bits | in the engine | see `licenses/` and the headers in llama.cpp |
| [Python](https://www.python.org) and Tcl/Tk | packages; on Linux, the build of [python-build-standalone](https://github.com/astral-sh/python-build-standalone) | PSF License, Tcl/Tk License |
| [NumPy](https://numpy.org) and the libraries it contains | arrays | BSD-3-Clause, see `licenses/` of the package |
| NVIDIA cuBLAS, cuBLASLt and CUDA runtime | packages | [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/), Attachment A |
| [Inno Setup](https://jrsoftware.org/isinfo.php) | Windows installer | Inno Setup License |
| [libgomp](https://gcc.gnu.org/projects/gomp/) | Linux package | GPL-3.0 with the GCC Runtime Library Exception |
| [AppImage runtime](https://github.com/AppImage/type2-runtime) | start of the Linux file | MIT |
| Microsoft Visual C++ runtime | Windows package | Microsoft Visual Studio license, redistributable files |

The NVIDIA and Microsoft files are not covered by the MIT License. They are unmodified, can only be used through GartyMoE, and must not be extracted to be distributed on their own.

No model is distributed. Each model has its own license.

GartyMoE is an independent project. It is not affiliated with or endorsed by ggml-org, NVIDIA, Microsoft, Nous Research or the authors of the models.
