# Local LLMs with llama.cpp and Isaac

Personal reference for the Dell Precision 7560 (Ubuntu 26.04, Core i7-11850H,
8 physical cores / 16 threads, 64 GB RAM, NVIDIA T1200 4 GB with nouveau/NVK).
Updated 2026-12-10.

## 1. Install and build llama.cpp (once)

llama.cpp runs GGUF models locally. `llama-cli` is the interactive terminal,
`llama-bench` measures inference speed, and `llama-server` exposes an
OpenAI-compatible HTTP API that Isaac can use.

Install build tools and Vulkan dependencies:

```bash
sudo apt update
sudo apt install git build-essential cmake curl libssl-dev \
    mesa-vulkan-drivers vulkan-tools libvulkan-dev glslc spirv-headers

vulkaninfo --summary

cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd ~/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --config Release -j8

./build/bin/llama-bench --list-devices
```

Skip `git clone` if `~/llama.cpp` already exists. The Vulkan build also supports
CPU inference; `-ngl 0` keeps model layers on the CPU. No CUDA installation is
needed. On this laptop, Vulkan0 is Intel UHD and Vulkan1 is NVIDIA T1200.

To update and rebuild an existing checkout:

```bash
cd ~/llama.cpp
git pull --ff-only
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --config Release -j8
./build/bin/llama-cli --version
```

Qwen4 CLI/benchmark experiments used build `b13148-3a4d30417` (2026-12-09).
Record the build when comparing results. For a separate CPU-only build, use
`cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF` followed by
`cmake --build build-cpu --config Release -j8`, and substitute `build-cpu/bin`
for `build/bin` below. This alternative build was not needed for the Qwen4 tests.

## 2. Qwen4-35B-A3B (recommended new candidate)

ISTA-DASLab's GSQ-RCO IQ3_XXS quantization plus the smaller Q8_0 n-gram table.
The MoE activates roughly 3B main parameters per token. Total model storage is
37.30 GB (34.73 GiB), including the separate memory-mapped n-gram table. The
Q8_0 table saves disk space; the model authors' quality benchmarks used BF16.

### Download (once)

Requires `uv` for `uvx`. Use exact file names: the earlier multi-pattern
`--include` command failed with our version of the Hugging Face CLI.

```bash
mkdir -p ~/models/qwen4
cd ~/models/qwen4

uvx --from huggingface_hub hf download \
    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    --local-dir .

ln -s ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

The symlink supplies the required second GGUF shard without duplicating 21.76 GB.
Skip `ln -s` if the correct link already exists. Always pass the first shard to
`-m`. The files downloaded on 2026-12-09 include the updated MTP weights.

### Start llama-server (terminal 1)

```bash
cd ~/llama.cpp

./build/bin/llama-server \
    -m ~/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --alias qwen4-35b-a3b \
    -ngl 0 \
    -t 8 \
    -c 16384 \
    --parallel 1 \
    --jinja \
    --reasoning off \
    --reasoning-effort off \
    --spec-type draft-mtp \
    --spec-draft-n-max 3 \
    --host 127.0.0.1 \
    --port 8080
```

Important settings:

- `-ngl 0`: no layer offload; testing 1, 2 and 4 NVIDIA GPU layers did not help.
- `-t 8`: best generation thread count among 4, 6, 8, 12 and 16 tested.
- `-c 16384 --parallel 1`: 16K context for a single active request.
- `--jinja`: use the GGUF's chat template (including tool-call formatting).
- Both reasoning switches are necessary in the tested CLI configuration.
  `--reasoning-effort off` alone caused a Jinja conflict with `enable_thinking=true`.
  `low` still spent nearly 2048 tokens thinking on a simple LRU-cache task.
- MTP (multi-token prediction) uses the model's built-in draft layer, proposing
  up to three tokens at a time for verification. No external draft model needed.

This server command is the recommended next configuration, not yet validated
end-to-end with Isaac. The same model, CPU, MTP and reasoning switches worked in
`llama-cli` at a 4096-token context. To debug MTP, replace its two options with
`--spec-type none`. For tasks requiring thinking, remove both `off` options
and optionally use `--reasoning-effort low` (not a hard token cap).

## 3. GPT-OSS-20B (previous CPU-only baseline)

OpenAI's MoE model, GGUF from ggml-org, MXFP4 (~11.27 GiB). The `-hf` argument
fetches the model if necessary and reuses the local cache on subsequent runs.
Specify MXFP4 explicitly to keep the intended quantization.

Stop the Qwen4 server with Ctrl+C before starting this one on the same port.

```bash
cd ~/llama.cpp

./build/bin/llama-server \
    -hf ggml-org/gpt-oss-20b-GGUF:MXFP4 \
    --alias gpt-oss-20b \
    -ngl 0 \
    -t 6 \
    -tb 8 \
    -c 16384 \
    --parallel 1 \
    --jinja \
    --host 127.0.0.1 \
    --port 8080
```

This restores the November CPU-only tuning (`-t 6 -tb 8`) and the 16K context
from the previous model-router configuration as a standalone server command.
The earlier successful CLI test used `-t 8 -c 8192`; reduce context to 8192 if
needed, and adjust Isaac's context override to match. Do not copy Qwen4-specific
MTP or reasoning switches into this configuration.

## 4. Connect Isaac (terminal 2)

First check that the server has loaded its model:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

The web chat UI is also available at <http://127.0.0.1:8080/>. The API endpoint
for clients is `http://127.0.0.1:8080/v1`. Keep it bound to loopback for local use.

Choose the alias of the running server (not both):

```bash
cd ~/isaac

MODEL=qwen4-35b-a3b
# MODEL=gpt-oss-20b

OPENAI_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_API_KEY=local \
uv run --project client isaac-client \
    --project-dir ~/playground \
    uv run --project . --no-active isaac \
    --model "openai-chat:$MODEL" \
    --context-window 16384
```

The dummy API key is for the local OpenAI-compatible provider; no OpenAI API
account or remote inference is needed. The context override tells Isaac to
manage/compact history against the actual llama-server context instead of the
model's advertised maximum. Replace `~/playground` with the target repository.
Start a fresh session when changing models; use `/quit` to exit Isaac.

Try a small task involving a file read, edit and test first. Qwen4's tool calling,
context-cache reuse and autonomous coding performance remain to be tested.
Isaac's shell tools are not an OS sandbox, so use a disposable playground first.

## 5. Benchmark reference

Local measurements from November 23–24 and December 9, 2026:

| Model / settings | Prompt t/s | Generation t/s |
| --- | ---: | ---: |
| GPT-OSS-20B, 4 threads, pp512/tg128 | 43.96 | 12.23 |
| Qwen4, 8 threads, pp512/tg128 | 73.66 | 10.21 |
| Qwen4, 8 threads, 16K prompt | 64.68 | — |
| Qwen4, real coding prompt, default reasoning, no MTP | 32.4 | 8.3 |
| Qwen4, real coding prompt, default reasoning, MTP | 28.7 | 10.5 |
| Qwen4, real coding prompt, low reasoning, MTP | 31.6 | 9.9 |
| Qwen4, real coding prompt, reasoning off, MTP | 31.4 | 12.6 |

GPT-OSS and Qwen4 were measured on different builds, and synthetic benchmarks
are not directly comparable with interactive generation. The MTP pair showed
~26.5% faster generation, but these were single runs with different output.
The final Qwen4 run produced code immediately; the 2048-token limit truncated
its unit tests. Coding correctness and real agent performance are not established.
A full uncached 16K prompt took about 4 min 13 s, so cache reuse matters.

## References

- [llama.cpp build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [llama-server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Qwen4 GGUF model card and downloads](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- [GPT-OSS-20B GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)
- Isaac's `README.md` and `client/README.md` for the client and agent options.
