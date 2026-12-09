# Host-Streamed Inline GPU Vision, Unpinned 1M Cold RAM KV & 12 GB VRAM Optimizations

This branch (`feat/host-vision-cold-ram-kv`) extends upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.29` / engine `0.1.78`, `q4_lite` Qwen4-35B-A3B) to maximize throughput, 1M-context memory elasticity, and multimodal latency on 12 GiB VRAM / 30–32 GiB RAM hosts (validated on RTX 3080 12 GiB `sm_86` + Ryzen 7 7800X3D).

The SSD-session branch adds [snapshots for idle Qwen4 conversations](QWEN4_SSD_SESSION.md).

All features are opt-in via environment variables / CLI flags so upstream defaults remain bit-for-bit compatible and rebasing onto future `upstream/main` releases stays clean.

---

## Summary of Changes

### 1. Inline Host-Streamed GPU Vision (`--mmproj` + `server.py` `InlineVision`)
Eliminates the 12 GiB trade-off between slow CPU vision (~1.1–18.5s) and losing ~1.5 GiB permanent VRAM to an external `strata-vision --gpu` process + second CUDA context.

- **Weight storage**: `VitGpu::load_host_streamed()` pre-converts `mmproj-BF16.gguf` once into host RAM (~858 MiB, **0 MiB permanent VRAM**, no second CUDA context).
- **Zero permanent VRAM**: During `ENC <image> <out>` in `strata --serve`, the engine borrows tail slots from `ExpertCache` (~214–323 MiB, including a temporary 32 MiB cuBLAS workspace via `cublasSetWorkspace`), streams the 27 ViT layers through 2×31 MiB pinned double-buffers overlapped with Tensor Core GEMMs, writes the `SVE1` file, and immediately refills the borrowed tail slots (~10–15 ms).
- **Server integration**: Set `"vision": {"inline": true, "mmproj": "/path/to/mmproj-BF16.gguf", "max_tokens": 4096}` in the `server.py` config JSON. `InlineVision` routes `ENC` over `strata --serve` stdin/stdout without spawning `strata-vision` or adding `--vram-reserve-mib`.
- **Measured on RTX 3080 12 GiB** (vs 8-thread CPU `VitCpu`):
  - `512×512` (256 img tok): `1,149 ms` CPU → **`77–86 ms`** inline GPU (**13.4–14.9× faster**), cosine `mean=0.999997` (`min=0.999854`).
  - `1920×1080` HD (2,040 img tok): `18,488 ms` CPU → **`948–956 ms`** inline GPU (**19.5× faster**), cosine `mean=0.999961`.

### 2. Unpinned Swappable Cold RAM KV Pool (`STRATA_KV_COLD=ram`)
Replaces upfront multi-GB `cudaHostAlloc` pinned RAM locking (5.63 GiB for 1M Q4_0 KV) with demand-paged, OS-swappable anonymous `mmap`.

- **Backing store**: Streamed QSA layers (`kv_mode == 1`) allocate cold KV via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `MADV_NOHUGEPAGE` (**0 bytes pinned**, demand-paged on write, swappable to OS swap).
- **Tiny shared pinned staging (~16.9 MiB total across all 10 layers)**:
  - 16 MiB shared `read_stage` (reused as 2×8 MiB double-buffered DMA for prefill `kv_stage_from_host` / `kv_unstage_to_host`).
  - 128-cell per-layer pinned `KvColdRing` (`~74 KiB/layer` in Q4_0, indexed by `pos & 127`) + pinned `miss_block`.
  - 256-byte pinned `KvColdDoorbell` + single auxiliary worker thread pinned to the last logical CPU (`PR_SET_TIMERSLACK=1`, 3–4 µs short spin + 5 µs crisp sleep → zero `ExpertPool` CPU contention).
- **CUDA Graph compatibility**:
  - Hot hits (`need == 0`) exit `cold_fetch_doorbell_kernel` in <1 µs with **zero host wakeup**.
  - Cold misses copy from unpinned `mmap` into `read_stage` and overlay any uncommitted intra-window cells from `KvColdRing` (O(page_size) = 4 checks per block).
  - `Verifier::commit` flushes only the `n_keep` accepted tokens into cold `mmap` (~2 µs); rejected drafts never pollute cold RAM.
  - `qsa_state_zero` calls `madvise(MADV_DONTNEED)` to instantly reclaim physical RAM on new conversations.
- **Parity**: Bit-for-bit identical across 256/256 tokens vs pinned mode under fixed expert slots; 3/3 needle recall at 32K & 200K with zero KV overflow (`--kv-resident 20480` = 117 MiB VRAM across all 10 QSA layers).

### 3. 1M Context & DFlash2 VRAM Savings (~1.46 GiB Recovered for `ExpertCache`)
- **`STRATA_IDX_FP8=1`**: Stores QSA `idx_pooled` in FP8 E4M3 instead of FP32 — saves **960 MiB VRAM** at 1M context (1,280 → 320 MiB) and reduces indexer scan bandwidth by 4×.
- **Dead RoPE table skip**: Skips allocating the unused 256 MiB FP32 `cos_tab`/`sin_tab` when both native RoPE and native QSA indexer compute rotations on the fly (`STRATA_ROPE_TABLE=1` restores the legacy table).
- **`STRATA_DF2_HOST_CB=1`**: Places DFlash2 BF16 selector codebooks (**242.5 MiB**) in mapped pinned host memory for zero-copy reads (~5 µs/round overhead).

---

## Build Example (CUDA `sm_86` + Zen 4, `q4_lite`)

```bash
cmake -S engine -B build-q4lite-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_MODEL_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-q4lite-sm86 --target strata -j
```

## Recommended Runtime Environment & Flags (12 GiB RTX 3080, 30 GiB RAM, 1M Context)

```bash
export STRATA_KV_COLD=ram
export STRATA_IDX_FP8=1
export STRATA_DF2_HOST_CB=1
export STRATA_DF2_HEAD=native
export STRATA_ADAPT_NOWAIT=1
export STRATA_GRAPH_PRIO=1
export STRATA_DF_PLE=1
export STRATA_LFUSE_PAIR=0
export STRATA_ENGINE_NICE=0
```

Key CLI flags:
```text
--pack <pack_dir>
--native <trunk40.gguf> --native-dense-gguf <trunk40.gguf>
--ple-gguf <shard2-ple.gguf> --ple-io direct
--expert-profile <profile.bin>
--draft dflash2 --draft-model <dflash2.pack> --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35
--mmproj <mmproj-BF16.gguf> --vision-max-tokens 4096
--max-context 1048576 --kv q4_0 --kv-resident 20480
--prefill auto --expert-cache auto --vram-reserve-mib 0
```

### Measured Benchmarks (RTX 3080 12 GiB, 1M Context + Inline GPU Vision + Unpinned Cold RAM KV)

| Quantization | MoE Slots (of 10,240) | Idle Free RAM (30 GiB Host) | Short CN | Code | Thinking (512) | 32K Prefill / Decode | 200K Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GSQ-RCO-IQ3_XXS` | 6,927 | 13.95 GiB | 196–204 tok/s | 234.1 tok/s | 309.8 tok/s | 4,748 / 226.7 tok/s | 4,311 / 219.6 tok/s |
| `GSQ-RCO-IQ2_S` | 8,427 | 15.99 GiB | 237.5 tok/s | 241.8 tok/s | 373.0 tok/s | — | — |
| `UD-IQ4_XS` | 4,667 | 9.31 GiB | 192.1 tok/s | 193.2 tok/s | 321.0 tok/s | — | — |

---

## Rebasing on Future Upstream Updates

```bash
git fetch upstream
git checkout feat/host-vision-cold-ram-kv
git rebase upstream/main
```
