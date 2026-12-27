# Branch `vega7-local`: stable-diffusion.cpp on AMD GCN iGPUs (Radeon Vega, gfx90c)

Used for a home server image service (Radeon Vega 7, Mesa RADV, Docker). The changes are patches for the bundled
`ggml` submodule in `patches/ggml/`, applied by `docker/Dockerfile.vulkan`; see `patches/ggml/README.md`.

| Patch | What | Effect (measured) |
|---|---|---|
| 0001 GCN scalar FA layouts for large heads | head size 512: d_split 16 (the default spilled ~1100 VGPRs and computed wrong results on RADV); 256: 8 rows | SDXL VAE decode 22.0 -> 20.3 s at 768x1344 |
| 0002 GCN scalar FA layouts for head sizes 128 and 64 | d_split 16 for 128 (guarded by head size % 64), 16 rows x 4 row groups for 64 | Anima DiT attention 445 -> ~620 GFLOPS on the server; SDXL UNet attention +12 % |
| 0003 GCN scalar FA split softmax | head size 128 layout without mask: the d_split lanes share max/exp instead of each computing all of it | Anima DiT attention 248 -> 155 ms on a Vega 8 (+60 %) |
| 0004 GCN large matmul tile for f16 | 128x128 mul_mm tile on iGPUs (uma) for f16 x f32 linears where it is faster: k % 128 == 0 and 128x128 tiles * k >= 672 Ki, or >= 128 tiles at k >= 4096, >= 80 at k >= 5120 (fitted on 1423 shapes); never for f16 x f16 (im2col convs, conv probe) | Anima linears at 4032 tokens on a Vega 8: -1..-24 % (k 2048, varies by run), -39 % (k 8192); SDXL GEGLU -1..-10 %; sweep total within 1.2 % of the best tile per shape; convs unchanged |
| 0005 chunked f16 accumulation in mul_mm | f16 sums per K block of 32, added into f32 sums (non-coopmat f16acc path) | NMSE vs CPU 4.4e-5 .. 2.4e-4 -> 7e-7 at UNet shapes; mul_mm -3 .. +10 % time on a Vega 8 |
| 0006 `GGML_VK_F32ACC` | env var forcing f32-accumulation matmul pipelines (reference for quality checks) | opt-in; +14 .. +59 % mul_mm time |
| 0007 bounded spin in the fence wait | spin at most ~1 ms, then block in `waitForFences` | a CPU core no longer spins through long VAE decodes; speed and output unchanged |

The same ggml changes are in the companion llama.cpp fork (0001/0002 on `vega7-local-llm`, 0003/0004 on
`vega7-dit-kernels`). With all four patches this ggml passes `test-backend-ops -o FLASH_ATTN_EXT` (6188/6188) and
`-o MUL_MAT` (2968/2968) on a Vega 8. With 0005 and 0006 on top (with or without 0004): MUL_MAT 2968/2968, MUL_MAT_ID 1561/1561.

Findings that are configuration, not code (measured on the server, 768x1344): `--type f16` for bf16 SDXL
checkpoints (bf16 is emulated on GCN: 18.2 -> 12.0 s per step), `--lora-apply-mode merge`, DMD2 LoRA at weight
1.0 with 6-8 LCM steps; Anima Turbo 8 steps with the TAEHV tiny VAE looks like 10 steps with the full VAE.
`--max-vram`, `--segmented-compute off`, VAE tiling and forced conv paths did not help. Step caching (easycache)
made Anima visibly grainy. The deployment (gateway, presets, measurements)
lives with the server.
