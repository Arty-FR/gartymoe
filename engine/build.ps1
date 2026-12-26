# Downloads llama.cpp, applies the patch and compiles. Usage: powershell -ExecutionPolicy Bypass -File engine/build.ps1 [-Archs native]
param([string]$Archs = '75-virtual;80-virtual;86-real;89-real;90-virtual;120-real', [int]$Jobs = [Environment]::ProcessorCount / 2)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$src = Join-Path $here 'llama.cpp'
function Invoke-Step { param([string]$Name, [scriptblock]$Do) & $Do; if ($LASTEXITCODE) { throw "$Name : code $LASTEXITCODE" } }

$rev = (Get-Content (Join-Path $here 'UPSTREAM')).Trim()
if (-not (Test-Path (Join-Path $src '.git'))) {
    Invoke-Step 'git init' { git init -q $src }
    Invoke-Step 'git fetch' { git -C $src fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $rev }
    Invoke-Step 'git checkout' { git -C $src -c core.autocrlf=false checkout -q FETCH_HEAD }
    foreach ($p in Get-ChildItem (Join-Path $here 'patches\*.patch') | Sort-Object Name) { Invoke-Step $p.Name { git -C $src apply --whitespace=nowarn $p.FullName } }
}

$ui = Join-Path $src 'ui\apps\chat\dist'
if (-not (Test-Path (Join-Path $ui 'index.html'))) {
    $version, $sha = (Get-Content (Join-Path $here 'WEBUI')).Trim() -split ' +'
    $archive = Join-Path $here 'webui.tar.gz'
    [Net.ServicePointManager]::SecurityProtocol = 'Tls12'
    Invoke-WebRequest -UseBasicParsing "https://huggingface.co/buckets/ggml-org/llama-ui/resolve/$version/dist.tar.gz?download=true" -OutFile $archive
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $sha) { throw 'web page: wrong SHA-256' }
    New-Item -ItemType Directory -Force $ui | Out-Null
    Invoke-Step 'tar' { tar -xzf $archive -C $ui }
}

$build = Join-Path $src 'build'
Invoke-Step 'cmake' { cmake -S $src -B $build -G 'Visual Studio 17 2022' -A x64 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON `
    -DGGML_CUDA=ON -DGGML_RPC=ON "-DCMAKE_CUDA_ARCHITECTURES=$Archs" '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;q4_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3' `
    -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF }
Invoke-Step 'build' { cmake --build $build --config Release --parallel $Jobs --target llama-server llama-fit-params llama-gguf-split }
"done: $(Join-Path $build 'bin\Release')"
