# Qwen4 idle conversation snapshots on SSD

The `feat/qwen4-ssd-session-cache` branch adds optional SSD snapshots to the [host-streamed vision and RAM KV build](HOST_VISION_COLD_KV.md). The active conversation uses the same cold RAM KV and GPU hot pages. When another request switches conversations, the outgoing state is written to SSD. A matching history restores the saved prefix before prefilling any new tokens.

The snapshot includes the Q4_0 KV, the FP8 pooled QSA index, recurrent state, image keys and the deepest turn checkpoint. Reads validate the file checksum and model and configuration fingerprints. Both transfers use bounded buffers to avoid a second full KV image in RAM. Already parked conversations can resume across restarts. Matching uses token and image prefixes, so edits earlier in the history can reduce reuse.

## Build and run on Linux

The tested CUDA target was `sm_86` with CUDA 13.3 and Python 3.12.

```sh
cmake -S engine -B build-q4lite-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build-q4lite-sm86 --target strata -j 2
```

Copy the [server configuration example](qwen4-sc117-ssd-serve.example.json) and replace its placeholder paths with the local SC117 pack, matching model components and runtime paths. Create the runtime and snapshot directories with owner-only access. With the existing Strata Python environment activated, run the server from the repository checkout.

```sh
python terminal/serve/server.py --engine strata \
  --config /path/to/strata-serve.json --no-api-key --offline
```

The example listens on loopback. It enables a 32 GiB snapshot budget and keeps 4 GiB of filesystem space free. Save and restore also require their staging memory plus 1.5 GiB of available RAM. The server exposes SSD reads, writes and usage in `/metrics` under `conversation_cache`. To return to single-conversation RAM reuse, remove the `--conversation-spill-*` arguments and set `--conversation-cache-mib 0`.

## Validation

Measured on an RTX 3080 12 GiB, Ryzen 7 7800X3D, 30.6 GiB RAM and an NVMe SSD running the SC117 UD-IQ4_XS model and DFlash2. Times cover the complete HTTP request for a short retrieval answer.

| Follow-up prompt tokens | Initial request | SSD switch back | Prefix reused | Newly prefilled |
|---:|---:|---:|---:|---:|
| 32,611 | 7.034 s | 0.405 s | 32,606 | 5 |
| 199,858 | 46.916 s | 1.463 s | 199,853 | 5 |
| 1,023,868 | 338.655 s | 8.070 s | 1,023,863 | 5 |

Consecutive turns reused RAM directly. Switching from the near-1M conversation to a cached 8K conversation released 5.38 GiB of anonymous resident memory. The median decode rates for the same short code-generation workload were 220.5 tok/s on the base profile and 217.5 tok/s with SSD snapshots enabled. Restart persistence, OpenAI and Anthropic image requests, 14 native cache tests and 16 Python monitoring and recovery tests passed.
