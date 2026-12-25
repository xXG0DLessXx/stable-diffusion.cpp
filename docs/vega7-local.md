# Branch `vega7-local`: stable-diffusion.cpp on AMD GCN iGPUs (Radeon Vega, gfx90c)

Used for a home server image service (Radeon Vega 7, Mesa RADV, Docker). The changes are patches for the bundled
`ggml` submodule in `patches/ggml/`, applied by `docker/Dockerfile.vulkan`; see `patches/ggml/README.md`.

| Patch | What | Effect (measured) |
|---|---|---|
| 0001 GCN scalar FA layouts for large heads | head size 512: d_split 16 (the default spilled ~1100 VGPRs and computed wrong results on RADV); 256: 8 rows | SDXL VAE decode 22.0 -> 20.3 s at 768x1344 |
| 0002 GCN scalar FA layouts for head sizes 128 and 64 | d_split 16 for 128 (guarded by head size % 64), 16 rows x 4 row groups for 64 | Anima DiT attention 445 -> ~620 GFLOPS on the server; SDXL UNet attention +12 % |

The same ggml changes are on the `vega7-local-llm` branch of the companion llama.cpp fork, checked there with
`test-backend-ops -o FLASH_ATTN_EXT` (6421/6421).

Findings that are configuration, not code (measured on the server, 768x1344): `--type f16` for bf16 SDXL
checkpoints (bf16 is emulated on GCN: 18.2 -> 12.0 s per step), `--lora-apply-mode merge`, DMD2 LoRA at weight
1.0 with 6-8 LCM steps; Anima Turbo 8 steps with the TAEHV tiny VAE looks like 10 steps with the full VAE.
`--max-vram`, `--segmented-compute off`, VAE tiling and forced conv paths did not help. Step caching (easycache)
made Anima visibly grainy. The deployment (gateway, presets, measurements)
lives with the server.
