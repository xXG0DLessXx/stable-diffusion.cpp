# Branch `vega7-local`: stable-diffusion.cpp on AMD GCN iGPUs (Radeon Vega, gfx90c)

Used for a home server image service (Radeon Vega 7, Mesa RADV, Docker). The changes are patches for the bundled
`ggml` submodule in `patches/ggml/`, applied by `docker/Dockerfile.vulkan`; see `patches/ggml/README.md`.

| Patch | What | Effect (measured) |
|---|---|---|
| 0001 GCN scalar flash attention | layouts per head size (512: d_split 16, the default spilled ~1100 VGPRs and computed wrong results on RADV; 256: 8 rows; 128: d_split 16; 64: 16 rows x 4 row groups) and split softmax for head size 128, also for few KV columns (cross-attention) | SDXL VAE decode 22.0 -> 20.3 s at 768x1344; SDXL UNet attention +12 %; Anima DiT attention 248 -> 155 ms on a Vega 8; Anima cross-attention (head size 128, < 1024 KV) 34.1 -> 23.0 ms |
| 0002 GCN large f16 matmul tile | 128x128 mul_mm tile on iGPUs (uma) for f16 x f32 linears where it is faster (rule fitted on 1423 shapes, never for f16 x f16 convs); warp split 64 x 128, WMITER 4 x TM 2 (bit-identical) | Anima linears at 4032 tokens up to -50 % vs 64x64, warp split another -5..-7 % (edits -5..-12 %); Anima sampling 164.4 -> 158.4 s, pixel-identical; convs unchanged |
| 0003 mul_mm accumulation | chunked f16 accumulation (f16 per K block of 32, then f32), `GGML_VK_F32ACC` reference switch | NMSE vs CPU 4.4e-5 .. 2.4e-4 -> 7e-7 at UNet shapes; mul_mm -3 .. +10 % time |
| 0004 bounded spin in the fence wait | spin at most ~1 ms, then block in `waitForFences` | a CPU core no longer spins through long VAE decodes; speed and output unchanged |

The flash-attention and accumulation changes are also in the companion llama.cpp fork. With all four patches this ggml
passes `test-backend-ops` MUL_MAT 2968/2968, FLASH_ATTN_EXT 6188/6188, CONV_2D 2013/2013, IM2COL 115/115 on a Vega 8.

Findings that are configuration, not code (measured on the server, 768x1344): `--type f16` for bf16 SDXL
checkpoints (bf16 is emulated on GCN: 18.2 -> 12.0 s per step), `--lora-apply-mode merge`, DMD2 LoRA at weight
1.0 with 6-8 LCM steps; Anima Turbo 8 steps with the TAEHV tiny VAE looks like 10 steps with the full VAE.
`--max-vram`, `--segmented-compute off`, VAE tiling and forced conv paths did not help. Step caching (easycache)
made Anima visibly grainy; 2027-01-01: taylorseer (2 of 8 steps skipped) leaves a mesh texture on scenery, cache-dit
(threshold 0.25, warmup 3: 1 of 8 skipped, -12 % sampling) stayed clean on four test images incl. an edit. The deployment (gateway, presets, measurements)
lives with the server.
