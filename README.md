# Cyber-Frost-35B-NVFP4 (Qwen4-35B-A3B DERISKED) on one 32 GB RTX 5090

Serve [Blackfrost-AI/Cyber-Frost-35B-NVFP4](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-NVFP4) — Blackfrost AI's
DERISKED (DWM + cyber-healed) ModelOpt `MIXED_PRECISION` NVFP4 derivative of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention,
256 NVFP4 routed experts top-8, BF16 backbone/attention/shared experts/hyper-connections, 128-shard FP8 PLE n-gram table
in host RAM, and 1-layer embedded MTP head) — on a **single 32 GB NVIDIA GeForce RTX 5090 (`sm_120`)** with TensorFold's
native CUDA engine.

- **Speed (single stream, embedded MTP):** **218–348 tok/s** (~1.7–2.3x over **140–152 tok/s** undrafted): **347.6 tok/s**
  on WebP OCR, **342.8 tok/s** on PNG OCR, **323.2 tok/s** on 2-image comparison, **293.2 tok/s** on JPEG OCR,
  **309.5 tok/s** on Python code generation, **294.4 tok/s** on thinking-on math, and **218–241 tok/s** across
  16K–197.5K context — with **bit-for-bit greedy parity** against undrafted decode.
- **Vision + Context (default):** ships with **`--vision` enabled** (27-layer BF16 Qwen-VL vision tower, up to 4 images
  per request — **PNG, JPEG, and WebP**) and a **196,608-token (192K)** window in **32 GB VRAM** (`30.17 GiB` peak VRAM
  at 186.6K combined image+text tokens, 100% multimodal OCR + needle retrieval). Disable vision
  (`VISION=false CONTEXT=262144`) to unlock the full **262,144-token** text window.
- **Host-RAM PLE n-gram table:** the 128-shard FP8 PLE table (~19 GiB) does zero matmuls and stays mapped in host RAM
  (`0 GiB` GPU VRAM).
- **Embedded MTP drafter:** loads `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` and packs the 256 draft-only routed
  experts from BF16 (`1.50 GiB`) to NVFP4 (`0.45 GiB`) on load — saving **1.05 GiB VRAM**, speeding up drafting by ~6%,
  and preserving exact rejection-sampled output tokens.
- **Engine:** the [`qwen4-35b-5090`](https://github.com/BobClawblaw/TensorFold/tree/qwen4-35b-5090) branch of
  [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold), pinned at `8b7bcdd51` (based on upstream
  [ashhart/TensorFold](https://github.com/ashhart/TensorFold) `df7412d48`).
- **API:** OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) on port
  `30000`, model `Cyber-Frost-35B-NVFP4`.

> **Compatibility:** The same branch and recipe also serve any `Qwen4-35B-A3B` checkpoint with the ModelOpt NVFP4
> experts + BF16 backbone + FP8 PLE layout (such as `RadixArk/Qwen4-35B-A3B-NVFP4` or
> `kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4`) by overriding `repo` and `revision` in `local.toml`.

## Requirements

- **GPU:** NVIDIA GeForce **RTX 5090** (32 GiB VRAM, Blackwell `sm_120`; also works on RTX PRO 6000 Blackwell `sm_120`
  or DGX Spark GB10 `sm_121` by setting `sm = 121`).
- **Host RAM:** **32+ GiB RAM** recommended (64–128 GiB ideal so the ~19 GiB FP8 PLE n-gram table stays hot in the Linux
  page cache).
- **Disk:** ~50 GB free for `Blackfrost-AI/Cyber-Frost-35B-NVFP4` (46.9 GB / 43.7 GiB) plus the Zig/CUDA build cache.
- **Toolchain:** [Zig 0.17.0](https://ziglang.org/download/) (pinned in TensorFold's `.zig-version`), CUDA Toolkit 13.x
  (`nvcc` 13.0–13.3 tested), `cmake` + C/C++ compiler (for building the pinned `libjpeg-turbo 3.1.4.1` and `libwebp 1.6.0`
  vision codecs automatically), Python 3.11+ (stdlib only, no pip packages required by `cuda/`), and `huggingface_hub`
  (`hf` / `huggingface-cli`) for downloads.

## Quick start

```sh
cp local.example.toml local.toml          # set paths (zig, nvcc, host, port) if needed
python3 -m cuda validate                  # validate config and print the exact serve command
python3 -m cuda up                        # downloads + stages tokenizer, builds pinned TensorFold, serves
```

Other commands:

| Command | What it does |
|---|---|
| `python3 -m cuda validate` | checks `recipe.toml` + `local.toml` + env overrides without touching disk or network |
| `python3 -m cuda download` | downloads pinned `Cyber-Frost-35B-NVFP4` + Qwen4 `tokenizer-compat/` and stages symlinked dir |
| `python3 -m cuda build` | creates a detached checkout/worktree at `8b7bcdd51` under `tf_cache`, runs `zig build native -Dsm=120`, and builds pinned `libjpeg-turbo 3.1.4.1` + `libwebp 1.6.0` into `../lib` |
| `python3 -m cuda up` | checks free VRAM via `nvidia-smi`, ensures weights & binary, starts the server and waits for `/v1/models` |
| `python3 -m cuda status` | prints pid, GPU memory usage, and `/v1/models` health |
| `python3 -m cuda logs [-n 40]` | tails the server log |
| `python3 -m cuda chat "PROMPT"` | sends a greedy completion to the running server and prints token speed |
| `python3 -m cuda down` | stops the server `up` started |
| `python3 -m cuda command` | prints the exact `tensorfold-native serve` command and environment |
| `python3 -m cuda systemd` | writes a systemd service unit under `tf_cache` (does not install or enable it) |

## What the `qwen4-35b-5090` TensorFold branch adds

Relative to upstream `ashhart/TensorFold` (`df7412d48`), [`8b7bcdd51`](https://github.com/BobClawblaw/TensorFold/commit/8b7bcdd51ba02948fba71e16e50acd30416e9a66)
is a 18-file bring-up targeting Qwen4-35B-A3B on 32 GB Blackwell GPUs:

- **Qwen4-35B-A3B Flash Next CUDA geometry:** updates the Flash Next CUDA shape constants and kernel instantiations from
  Flash Next 125B (`2560 / 48L / 512E / top-10 / 640 / 24q / 48v / 320hc`) to Qwen4-35B-A3B
  (`2048 / 40L / 256E / top-8 / 512 / 16q / 32v / 256hc`, `proj_n=9856`, `out_k=4096`, `conv_dim=8192`,
  `proj_width=12352`), including `hc_writeback_norm<*, 8, 4>` in `flashnext_hc.cu` and the `<16, 32>` Gated DeltaNet
  templates in `flashnext_gdn.cu` / `flashnext_batch.cu`.
- **Embedded MTP fused-BF16 expert loading & NVFP4 packing:** `Blackfrost-AI/Cyber-Frost-35B-NVFP4` (like
  `RadixArk/Qwen4-35B-A3B-NVFP4`) stores the MTP layer's 256 routed experts as fused BF16 tensors
  (`mtp.layers.0.mlp.experts.gate_up_proj` `[256, 1024, 2048]` and `down_proj` `[256, 2048, 512]`, `1.50 GiB`).
  `cuda_modelopt_experts.zig` quantizes and packs those draft-only experts on load to NVFP4 (`0.45 GiB`), freeing
  `1.05 GiB` of VRAM so the full **262,144-token** window + embedded MTP fits inside 32 GB VRAM, while running MTP
  drafting on the native `nvfp4_experts.cu` kernels.
- **Tokenizer staging:** `Cyber-Frost-35B-NVFP4` ships `tiktoken.model` without `tokenizer.json`. `cuda/weights.py`
  symlinks `tokenizer.json`, `chat_template.jinja`, and `tokenizer_config.json` from `Qwen/Qwen4-35B-A3B`'s official
  `tokenizer-compat/` directory (same 248,320-token vocabulary) alongside the checkpoint shards without modifying the
  Hugging Face cache.

> Note: this branch replaces the compile-time 125B Flash Next CUDA geometry in-place for a dedicated 35B binary. Upstream
> dual-shape support (serving both 125B and 35B from one binary) is tracked in
> [ashhart/TensorFold#6281](https://github.com/ashhart/TensorFold/issues/6281).

## Measured results

Measured on **1× NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, `sm_120`, driver `615.71.09`) + 123 GiB RAM + AMD Ryzen 9 9950X3D**,
Linux x86_64, Zig `0.17.0`, CUDA `13.3` (`nvcc 13.3.73`), serving `Blackfrost-AI/Cyber-Frost-35B-NVFP4@a7a2126a2034`,
TensorFold `qwen4-35b-5090@8b7bcdd51`, greedy (`temperature=0`):

### Default: Vision (`--vision`) + `196,608` context + embedded NVFP4-packed MTP (`TF_FLASHNEXT_CHUNK=512`, `--prompt-cache-gib 0`)

Loading the 27-layer BF16 Qwen-VL vision tower adds **`~1.53 GiB`** (`model 24.75 GiB`, leaving `5.10 GiB` after the
`1.0 GiB` reserve → `4.99 GiB` for one full **`196,608`-token** window with MTP, `25,982–26,188 MiB` idle in
`nvidia-smi`). `python3 -m cuda build` / `up` automatically builds and installs pinned `libjpeg-turbo 3.1.4.1`
(`libturbojpeg.so.0`) and `libwebp 1.6.0` (`libwebpdecoder.so.3`) into `../lib` next to `tensorfold-native` so **PNG,
JPEG, and WebP** all work out of the box (or point `[engine].lib_dir` at prebuilt libraries, including optional
`libtfgrammar.so` from `xgrammar v0.2.8` for structured outputs / `tool_choice="required"`).

| Test | Input | Prompt | Out | TTFT | Decode | Accepted | Peak VRAM | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `vision-png-ocr` (cold 1st call) | 1× PNG (640×360) | 263 | 46 | `2.910s` | **342.8 tok/s** | 29/31 (93.5%) | 25.6 GiB | **PASS** (red circle + verbatim OCR) |
| `vision-jpeg-ocr` | 1× JPEG (640×260) | 201 | 49 | **`0.130s`** | **293.2 tok/s** | 28/42 (66.7%) | 25.6 GiB | **PASS** (blue circle + `"JPEG-OK: 4096"`) |
| `vision-webp-ocr` | 1× WebP (640×260) | 201 | 38 | **`0.060s`** | **347.6 tok/s** | 25/29 (86.2%) | 25.6 GiB | **PASS** (orange square + `"WEBP-OK: 8192"`) |
| `vision-multi-2img` (warm) | 2× PNG (640×360) | 492 | 256 | **`0.121s`** | **323.2 tok/s** | 161/241 (66.8%) | 25.6 GiB | **PASS** (both shapes + 4 text lines) |
| `text-parity-aslr` (with `--vision`) | text only | 43 | 187 | `0.021s` | **235.2 tok/s** | 88/141 (62.4%) | 25.6 GiB | **Exact SHA** (`58745ee69e8a`) |
| `vision-186k-needle` (cold) | 1× PNG (800×240) + ~186K log | 186,591 | 29 | `23.603s` | **237.7 tok/s** | 18/34 (52.9%) | **30.2 GiB** (`1.67 GiB` free) | **PASS** (text key + visual OCR + shape) |

### Full quality & exactness scorecard (`recipe-harness --plan full`, `196,608` + `--vision`)

Measured end-to-end against the live default systemd server (`bdb3ae0` / `8b7bcdd51`, `25,982 MiB` idle VRAM, 22m 33s total, greedy thinking-off for suite benchmarks):

- **Ruler throughput (`c=1`, `ttft 0.02s`, zero session slowdown):**
  - Fresh: **`273.2`** prose / **`331.1`** code / **`308.3`** structured / **`303.9`** list tok/s (`2.38 tok/round`, `64%` MTP accepted, `7.8 ms/round`)
  - After full suite: **`274.5`** prose / **`332.6`** code / **`309.0`** structured / **`300.3`** list tok/s (`2.23 tok/round`, `64%` MTP accepted, `7.3 ms/round`)

| Category | Check | Score | Notes |
|---|---|---:|---|
| Exactness | `drafts` | **12/12** | Bit-for-bit identical (`280` drafted vs `156` undrafted tok/s, `1.79×`) |
| Exactness | `concurrent` | **12/12** | 4 concurrent requests identical to solo |
| Exactness | `sampling` (harness) | **9/9** | Seeded replies identical on repeat and undrafted, `0` errors |
| Exactness | `structured` (harness) | **18/18** | `18/18` obey, `12/12` drafted == plain, bad regex → HTTP `400` |
| Exactness | `tools` (harness) | **5/5** | All 5 tool cases right |
| Exactness | `behaviour` + `repetition` | **38/38** | `streaming 4/4`, `multiturn 8/8`, `stop 3/3`, `thinking 10/10`, `copy 2/2`, `max-tokens 3/3`, `repetition 8/8` (`0.13%` 4-gram repeat) |
| Multimodal | `vision` | **12/12** | 100% of visual probes right |
| Long-Context | `long-context` (to `114K`) | **42/42** | Needles `12/12`, spread facts `10/10` @ `28K`, `57K`, `114K` (`8,039 tok/s` min prefill) |
| Quality | **GSM8K** | **246/250 (98.4%)** | 1 reply (`#119`) hit suite's `1024`-token cap |
| Quality | **HumanEval** (pass@1) | **153/164 (93.3%)** | Sandboxed execution |
| Quality | **MGSM** (8 languages) | **215/240 (89.6%)** | `ru 29`, `zh 28`, `de/es/fr/bn 27`, `ja/sw 25` |
| Quality | **MMLU** (57 subjects × 6) | **299/342 (87.4%)** | |
| Quality | **JSON** (suite) | **28/30 (93.3%)** | |
| Quality | **Tools** (suite) | **53/60 (88.3%)** | |
| Quality | **IFEval** | **117/150 (78.0%)** | `117/150` loose, `110/150` strict |

### Optional: Text-only full `262,144` context + embedded NVFP4-packed MTP (`VISION=false CONTEXT=262144`)

Disabling the vision tower frees `~1.53 GiB` (`6.60 GiB` left for streams) so the full **`262,144`-token** window + MTP
fits in 32 GB VRAM:

```sh
VISION=false CONTEXT=262144 python3 -m cuda up
```

| Test | Prompt | Out | TTFT | Prefill | Decode | Accepted | Needle | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `parity-aslr` (no-think) | 43 | 187 | `0.036s` | 904 tok/s | **251.8 tok/s** | 88/141 (62.4%) | — | 24.1 GiB |
| `code-rbtree-512` (no-think) | 47 | 512 | `0.019s` | 2,359 tok/s | **309.5 tok/s** | 308/455 (67.7%) | — | 24.1 GiB |
| `math-512` (thinking on) | 64 | 512 | `0.031s` | 2,020 tok/s | **294.4 tok/s** | 306/460 (66.5%) | — | 24.1 GiB |
| `ctx-16k` (cold) | 16,321 | 256 | `1.921s` | 8,495 tok/s | **228.5 tok/s** | 128/211 (60.7%) | **PASS** | 24.6 GiB |
| `ctx-64k` (cold) | 66,239 | 256 | `7.982s` | 8,298 tok/s | **241.1 tok/s** | 132/214 (61.7%) | **PASS** | 25.8 GiB |
| `ctx-128k` (cold) | 129,421 | 256 | `16.023s` | 8,077 tok/s | **217.6 tok/s** | 125/202 (61.9%) | **PASS** | 27.3 GiB |
| `ctx-200k` (cold) | 197,563 | 256 | `25.106s` | 7,869 tok/s | **218.7 tok/s** | — | **PASS** | **29.0 GiB** |

### Exact greedy parity (plain vs BF16 MTP vs NVFP4 MTP)

| Prompt | Plain (`--no-drafts`) | BF16 MTP (`196k`) | NVFP4 MTP (`262k`) | Token SHA |
|---|---:|---:|---:|---|
| ASLR/DEP (`187` tok) | 151.5 tok/s | 236.4 tok/s (86/143) | **251.8 tok/s** (88/141) | `58745ee69e8a` (identical) |
| Red-Black Tree (`512` tok) | ~152 tok/s | 291.6 tok/s (306/445) | **309.5 tok/s** (308/455) | `180439bb7d63` (identical) |

### Optional: 2 concurrent streams (`122,880` text-only or `90,112` with vision)

This recipe ships with **single-user `196,608` context + vision by default** (`vision = true`, `parallel = 1`,
`context = 196608`). Because Flash Next CUDA uses BF16 KV caches (`~25.4 KiB/token` + `204 MiB` fixed state per stream
with MTP), two simultaneous `262K` or `196K` streams exceed the stream budget left on a 32 GB RTX 5090.

For **2 simultaneous connections** with embedded NVFP4-MTP still enabled:
- **Text-only (`2 × 122,880` = `245,760` combined, `2 × 3.18 GiB <= 6.60 GiB`):** `VISION=false CONTEXT=122880 PARALLEL=2 python3 -m cuda up`
- **With vision (`2 × 90,112` = `180,224` combined, `<= 5.10 GiB`):** `CONTEXT=90112 PARALLEL=2 python3 -m cuda up`

Or in `local.toml` (text-only 2-stream):

```toml
[serve]
vision = false
context = 122880
parallel = 2
```

Verified concurrent 2-connection stress tests on the same RTX 5090 (`temperature=0`, `TF_FLASHNEXT_CHUNK=512`,
`--prompt-cache-gib 0`, `24,412 MiB` idle VRAM):

| Test | Prompts (per stream) | Out (per stream) | Per-Stream Decode | Combined / Notes | MTP Accepted | Peak VRAM | Result |
|---|---:|---:|---:|---|---:|---:|---|
| Parity overlap (ASLR + RBTree) | 43 + 47 | 187 + 512 | `219.4` / `303.8 tok/s` | `397.7 tok/s` wall (`0.83s` overlap, `queued=0.000s`) | 88/141 (62%) / 308/447 (69%) | 24.3 GiB | **Exact solo SHA** (`58745ee69e8a`, `180439bb7d63`) |
| Sustained 512 + 512 decode | 46 + 47 | 512 + 512 | `270.1` / `252.8 tok/s` | **`495.9 tok/s` aggregate** (`1.87s` overlap, `508 tok/s` peak) | 313/433 (72%) / 295/433 (68%) | 24.3 GiB | **PASS** |
| Mid-long concurrent needles | 55,815 + 55,815 (`111.6K`) | 13 + 13 | `68.3` (during prefill) / `241.1 tok/s` | `ttft 7.4s / 13.3s` | 7/22 / 8/22 | 27.1 GiB | **2/2 PASS** |
| Long concurrent needles | 94,157 + 94,157 (`188.3K`) | 13 + 13 | `108.9` (during prefill) / `238.5 tok/s` | `ttft 12.7s / 22.8s` | 8/21 / 8/23 | 29.0 GiB | **2/2 PASS** |
| Near-cap + 256-tok decode | 117,656 + 117,657 (**`235.3K`**) | 256 + 256 | `65.2` (while s2 prefills) / **`223.1 tok/s`** | `ttft 16.1s / 30.0s`, `wall 31.1s` | 134/197 (68%) / 126/195 (65%) | **30.1 GiB** (`1.75 GiB` free) | **2/2 PASS** |

### Undrafted baseline (`--no-drafts`, `65,536` context, default `8192` solo chunk, `--prompt-cache-gib 1`)

| Test | Prompt | Out | TTFT | Prefill | Decode | Needle | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short-512` (no-think) | 58 | 512 | `0.045s` | 1,277 tok/s | 151.4 tok/s | — | 26.5 GiB |
| `short-512` (thinking) | 75 | 512 | `0.028s` | 2,701 tok/s | 152.2 tok/s | — | 26.6 GiB |
| `ctx-2k` (cold) | 2,292 | 256 | `0.192s` | 11,921 tok/s | 143.0 tok/s | **PASS** | 26.7 GiB |
| `ctx-16k` (cold) | 19,009 | 256 | `1.467s` | **12,954 tok/s** | 140.1 tok/s | **PASS** | 27.2 GiB |
| `ctx-32k` (cold) | 38,613 | 256 | `3.004s` | **12,856 tok/s** | 143.8 tok/s | **PASS** | 27.2 GiB |

> **Prefill vs context trade-off:** `chunk = 512` keeps scratch at `~0.27 GiB` so the full `262,144` context + MTP fits
> comfortably in 32 GB VRAM (~8.0–8.5k tok/s cold prefill). If you only need `65,536`–`131,072` context, raising
> `chunk = 2048` (or `4096`) and `prompt_cache_gib = 1` lifts cold prefill to ~12–13k tok/s.

## Settings

All keys live in [recipe.toml](recipe.toml) and can be overridden in `local.toml` or via upper-case environment variables
(e.g. `PORT=8888 CONTEXT=131072 CHUNK=2048 python3 -m cuda up`).

| Key | Default | Meaning |
|---|---|---|
| `vision` | `true` | Load the 27-layer BF16 Qwen-VL vision tower (`--vision`, ~1.53 GiB VRAM, up to 4 images/request); set `false` for full 262K text context |
| `context` | `196608` | Context window in tokens (`1` to `262144`; `196608` fits 32 GB RTX 5090 with `--vision` + MTP) |
| `parallel` | `1` | Concurrent request streams (`1` ships default for 192K + vision + MTP; set `2` with `context = 90112` or `vision = false, context = 122880`) |
| `profile` | `"chat"` | `"chat"` (embedded MTP drafts) or `"reference"` (`--no-drafts`) |
| `drafts` | `true` | Enable embedded 1-layer MTP drafting |
| `chunk` | `512` | `TF_FLASHNEXT_CHUNK` / `TF_FLASHNEXT_CHUNK_SOLO` prefill pass width |
| `thinking` | `false` | Default thinking mode (`--no-thinking`; per-request `enable_thinking: true` still works) |
| `prompt_cache_gib` | `0.0` | Device memory budget for kept prompt states across turns |
| `sm` | `120` | CUDA target SM (`120` for RTX 5090 / RTX PRO 6000 Blackwell, `121` for GB10) |
| `build_codecs` | `true` | Automatically build pinned `libjpeg-turbo 3.1.4.1` and `libwebp 1.6.0` into `../lib` when `vision = true` |
| `lib_dir` | `""` | Optional directory with prebuilt `libturbojpeg.so.0`, `libwebpdecoder.so.3`, and/or `libtfgrammar.so` |
| `min_vram_mib` | `30000` | Minimum free GPU VRAM checked by `up` via `nvidia-smi` (`0` skips check) |

## Licenses

- Recipe scripts, tests, and docs: MIT License ([LICENSE](LICENSE))
- TensorFold engine: Apache License 2.0 ([NOTICE](NOTICE), [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt))
- `Blackfrost-AI/Cyber-Frost-35B-NVFP4` & `Qwen/Qwen4-35B-A3B` tokenizer: Apache License 2.0
