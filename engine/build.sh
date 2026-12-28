#!/bin/sh
# Same steps as build.ps1 for Linux. ARCHS=native compiles only for the GPUs of this machine.
# The libraries are searched beside the programs, the folder can be moved.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=$here/llama.cpp
if [ ! -d "$src/.git" ]; then
    git init -q "$src"
    git -C "$src" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$(cat "$here/UPSTREAM")"
    git -C "$src" checkout -q FETCH_HEAD
    for p in "$here"/patches/*.patch; do git -C "$src" apply --whitespace=nowarn "$p"; done
fi
ui=$src/ui/apps/chat/dist
if [ ! -f "$ui/index.html" ]; then
    read -r version sha < "$here/WEBUI"
    curl -fL -o "$here/webui.tar.gz" "https://huggingface.co/buckets/ggml-org/llama-ui/resolve/$version/dist.tar.gz?download=true"
    echo "$sha  $here/webui.tar.gz" | sha256sum -c -
    mkdir -p "$ui"
    tar -xzf "$here/webui.tar.gz" -C "$ui"
fi
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DGGML_CUDA=ON -DGGML_RPC=ON "-DCMAKE_CUDA_ARCHITECTURES=${ARCHS:-75-virtual;80-virtual;86-real;89-real;90-virtual;120-real}" \
    "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;q4_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" \
    -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$src/build" --parallel "${JOBS:-$(nproc)}" --target llama-server llama-fit-params llama-gguf-split
echo "done: $src/build/bin"
