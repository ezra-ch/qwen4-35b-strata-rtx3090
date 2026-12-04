# Qwen4-35B-A3B on Strata — RTX 3090 recipe

Step-by-step recipe for serving **Qwen4-35B-A3B** on a single **RTX 3090 24 GiB** with the Strata engine, DFlash2 speculative drafting, CPU-resident vision, and a **262,144-token** context window.

Measured on an Arch Linux RTX 3090 box (driver 610.57.04, CUDA 12.x) on 2026-12-04.

## What you get

| Item | Value |
|---|---:|
| Model | `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ3_XXS` |
| Engine | Strata `0.1.73` + qwen4/sm_86 patch (`patches/strata-qwen4-rtx3090.patch`) |
| Context | `262,144` tokens, INT8 KV, all KV VRAM-resident at short context |
| Drafting | DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) |
| Vision | CPU `strata-vision`, ~1 GiB RAM, zero VRAM |
| Peak decode | **~401 tok/s** (high draft-acceptance counting prompt) |
| Context sweep | **~132–182 tok/s** at 0.6K–240K prompt tokens on a story prompt |

## Resource usage

Measured on the RTX 3090 (24,576 MiB) during the context sweep:

| Resource | Usage |
|---|---:|
| VRAM | ~18.8 GiB used / ~5.3 GiB free (`nvidia-smi`); engine reported 6,559 MiB free right after load before KV growth |
| Expert cache | 13.20 GiB VRAM for all 10,240 experts at short context; ~8.5K slots (~11 GiB) at 240K prompt as KV grows |
| KV cache | INT8, `--kv-grow`; 245,760 cells = 2.42 GiB at the 240K benchmark point |
| PLE table | ~10.7 GiB in RAM (`--ple-io ram` auto-selected) |
| Vision | CPU `strata-vision`, ~1 GiB RSS, `"gpu": false` |
| Conversation cache | 2 GiB budget (`--conversation-cache-mib 2048`) |
| CPU | engine pool 11 workers + vision `threads: 12` on a 12C/24T host |

The card is intentionally packed: all experts resident at short context, then KV growth buys context by giving some expert slots back. That trade is why decode is fastest at short context and slower at 128K+.

## Files in this repo

| Path | Purpose |
|---|---|
| `patches/strata-qwen4-rtx3090.patch` | Strata source patch: qwen4exp support + sm_86 optimizations + causal DFlash2, against `origin/main` `781d7d55` (v0.2.25) |
| `config/qwen4-3090.json` | Strata serve profile used on the 3090 |
| `serve.sh` | Launch helper |
| `bench/decode_tps.py` | Context-sweep decode benchmark |
| `bench/peak_decode.py` | Short-context peak decode benchmark |
| `bench/results-*.jsonl` | Raw benchmark output |

## 1. Build Strata

```bash
git clone https://github.com/saatvik-viniak/Strata.git strata
cd strata
git checkout 781d7d55abe30e99eb9394a8601f68536cf99f6c   # v0.2.25 / engine 0.1.73
git apply /path/to/qwen4-35b-strata-rtx3090/patches/strata-qwen4-rtx3090.patch
```

Build the q4_lite engine for sm_86 and the CPU vision reader:

```bash
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j"$(nproc)"

cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j"$(nproc)"
```

On sm_86 the engine enables its exact speed switches by default (`STRATA_SM86_PERF=1`); you do not need to set them.

## 2. Download model files

You need the `hf` CLI (`huggingface-cli` on older installs) and ~80 GiB free disk.

```bash
MODEL_DIR=$HOME/qwen4/models/qwen4
mkdir -p "$MODEL_DIR/dflash2"

hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf \
  mmproj-F16.gguf \
  --local-dir "$MODEL_DIR"

hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  config.json model.safetensors \
  --local-dir "$MODEL_DIR/dflash2"
```

## 3. Convert the GGUF into Strata packs

The Python tools need `numpy`; the runs below used `~/strata-venv`.

```bash
python3 -m venv ~/strata-venv
~/strata-venv/bin/pip install numpy
PY=$HOME/strata-venv/bin/python
cd ~/strata

SHARD1=$HOME/qwen4/models/qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
SHARD2=$HOME/qwen4/models/qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf

# 40-block trunk view (drops the in-file MTP block and the PLE table)
$PY terminal/tools/qwen4_split_gguf.py --gguf "$SHARD1" --out $HOME/qwen4-trunk40.gguf

# dense/expert pack for the engine
$PY terminal/tools/iq_pack.py --gguf $HOME/qwen4-trunk40.gguf --out $HOME/pack-trunk40 --compat-bf16

# uniform 40 x 256 expert profile
$PY terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out $HOME/expert-profile-qwen4.bin

# DFlash2 drafter pack
$PY terminal/tools/dflash2_pack.py \
  $HOME/qwen4/models/qwen4/dflash2/model.safetensors \
  $HOME/qwen4/models/qwen4/dflash2/config.json \
  $HOME/df2-qwen4.pack
```

`--ple-gguf` must point at the shard that contains `per_layer_token_embd.weight` — for `UD-IQ3_XXS` that is shard `00002-of-00002`.

## 4. Serve

Copy `config/qwen4-3090.json` to `~/strata-run/qwen4-3090.json` and edit the `/home/user/...` paths to your layout. Then:

```bash
bash /path/to/qwen4-35b-strata-rtx3090/serve.sh
# or directly:
~/strata-venv/bin/python ~/strata/terminal/strata.py serve \
  --profile ~/strata-run/qwen4-3090.json \
  --host 0.0.0.0 --port 8888 --offline
```

Wait for `strata serve: session is up`, then check:

```bash
curl -s http://localhost:8888/health
curl -s http://localhost:8888/v1/models | python3 -m json.tool | head -40
```

Key config points in `qwen4-3090.json`:

- `"parallel": 1` — one slot, maximum single-stream speed.
- `"max-context": "262144"`, `"kv": "int8"`, `"kv-grow"` — native trained context; KV grows into free VRAM.
- `"vram-reserve-mib": 256`, `"prefill": 1024` — squeezes the card so all 10,240 expert slots fit at short context.
- `"expert-cache": "auto"` — VRAM expert cache; at long context the engine trades some expert slots for KV.
- `"drafting": "dflash2"` with `"tap": "block-input"`.
- `"vision": { "gpu": false, ... }` — ViT/mmproj stay in RAM.

## 5. Benchmarks

### Peak decode (short context, high draft acceptance)

Prompt: `Count from 1 to 500, separated by commas.` — 800 completion tokens, `temperature=0`, `reasoning_effort=low`.

| Run | Prompt tok | Completion tok | Decode TPS | Draft accepted |
|---:|---:|---:|---:|---:|
| 0 | 45 | 800 | 400.6 | 644/664 |
| 1 | 45 | 800 | 401.5 | 644/662 |
| 2 | 45 | 800 | 401.0 | 644/664 |
| **median** | | | **401.0** | ~97% |

### Decode TPS vs prompt context

Same endpoint, 512 completion tokens per row, story-generation prompt after inert record filler (`bench/decode_tps.py`).

| Approx context | Prompt tok | Completion tok | Decode TPS | Prefill TPS | Draft accepted |
|---:|---:|---:|---:|---:|---:|
| ~0.6K | 588 | 512 | 181.8 | 1,530 | 191/285 |
| ~6.8K | 6,766 | 512 | 173.2 | 2,330 | 187/288 |
| ~31.5K | 31,547 | 512 | 167.1 | 2,460 | 177/255 |
| ~64.5K | 64,523 | 512 | 166.8 | 2,434 | 191/269 |
| ~130.5K | 130,537 | 512 | 150.6 | 2,359 | 189/285 |
| ~196.5K | 196,522 | 512 | 142.0 | 2,282 | 207/285 |
| ~240.2K | 240,209 | 512 | 131.7 | 2,237 | 191/271 |

Notes:

- Decode TPS is `timings.predicted_per_second` from `/v1/chat/completions`.
- The context sweep uses a story prompt, so draft acceptance is lower than the counting prompt; real agent traffic in `engine.log` showed roughly **160–266 tok/s** depending on acceptance and context.
- As context grows, `--kv-grow` expands KV and the expert cache gives up some slots; that is the main reason decode slows at 128K+.

## Troubleshooting

- **Only one model server at a time.** Check `nvidia-smi`; stop docker/inkling/vLLM before launching Strata.
- **Disk:** budget ~80 GiB (GGUF shards ~28.7 GiB, trunk GGUF ~16 GiB, packs ~1.3 GiB, DFlash2 ~0.5 GiB, mmproj ~0.9 GiB).
- **RAM:** the PLE table is ~10.7 GiB. The engine auto-selects `--ple-io ram`; `ulimit -l unlimited` lets it lock the table for a few percent faster decode.
- **OOM / won't start:** lower `--max-context` (try 131072) or raise `--vram-reserve-mib`; `--expert-cache auto` will shrink residency to fit.
- **Vision:** keep `"gpu": false`. Setting it true spends VRAM you need for experts/KV.
