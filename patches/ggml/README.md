# Patches for the bundled ggml

Applied on top of the `ggml` submodule at build time (`docker/Dockerfile.vulkan` does this). To apply by hand
from the repository root:

    for p in patches/ggml/*.patch; do git apply -p1 --directory=ggml "$p"; done

- `0001-vulkan-GCN-scalar-FA-layouts-for-large-heads.patch`: on AMD GCN (wave64, e.g. Vega iGPUs) the scalar
  flash-attention kernel's default layout for many query rows keeps 4 x HSV/8 output values per thread. At head
  size 512 that spills ~1100 VGPRs, runs at ~6% of peak and gives wrong results on RADV (measured in llama.cpp
  with gemma-4: KLD 0.04 against the non-flash-attention path; with this layout 0.000000). Uses d_split 16 for
  head size >= 512 (3.9x faster on a Vega 8) and 8 rows per workgroup for head size 256 (+12 %). In SDXL this is
  the VAE mid-block attention (one 512-wide head over all latent pixels). The same change is in llama.cpp's
  vega7-local-llm branch of the companion fork.
- `0002-vulkan-GCN-scalar-FA-layouts-for-head-sizes-128-and-64.patch`: the same idea for head size 128
  (d_split 16, guarded by head size % 64 == 0; Anima/Cosmos DiT self-attention 408 -> 600 GFLOPS on a Vega 8) and
  head size 64 (16 rows over 4 row groups; SDXL UNet self-attention 464 -> 522 GFLOPS). llama.cpp's
  test-backend-ops -o FLASH_ATTN_EXT passes (6421/6421) with the identical change.
- `0003-vulkan-GCN-scalar-FA-split-softmax-over-d_split-lanes.patch`: in the head size 128 GCN layout (16 rows,
  d_split 16) the 16 lanes that share a set of KV columns each computed the whole softmax; they now reduce-scatter the
  partial scores so max/exp run once per score, then gather P for P*V. Only without mask, softcap, sparse or row-list
  KV and with f16/f32 K/V. Anima/Cosmos DiT self-attention (4032 tokens, 16 x 128) 248 -> 155 ms on a Vega 8 (+60 %).
  Same change as the companion llama.cpp fork (there without the exp2 path, which this ggml does not have).
- `0004-vulkan-GCN-large-matmul-tile-for-f16-weights-on-iGPUs.patch`: on GCN iGPUs (uma, RADV) the existing
  128x128 mul_mm tile for f16 weights x f32 activations (linear layers) where it is faster than 64x64:
  `ggml_vk_gcn_f16_large_tile()` takes it if k % 128 == 0 (otherwise its unaligned shader is 10-50 % slower, 2x at
  k 2880) and there is enough work per 128x128 output tile: tiles * k >= 672 Ki, or >= 128 tiles at k >= 4096, >= 80
  at k >= 5120 (less work: up to 2x slower). Fitted on a Vega 8 from 1423 shapes (m 320..16384, n 77..16128, k
  128..14336), interleaved A/B per shape, run twice: the sum over all shapes is within 1.2 % of the best tile per shape
  (64x64 everywhere: +41 %, the earlier m, n >= 1024, k >= 2048 gate: +17-18 %), and where it picks 128x128 it is at most
  ~5 % slower than 64x64. f16 x f16 (sd.cpp's im2col convolutions) never uses it: there it is 2.3x slower, and it made
  sd.cpp's startup conv probe switch all convolutions to the slower direct path. BK stays 16, so results are
  bit-identical to the 64x64 tile (also with 0005). Anima DiT linears at 4032 tokens: 2048 x 2048 38.5 -> 29.1 ms
  (other run 28.0 -> 27.8), MLP up (8192 x 2048) 152 -> 122 ms, MLP down (k 8192) 189 -> 115 ms; SDXL GEGLU
  (10240 x 1280 at 1024 tokens) 26.4 -> 24.4 ms; convolutions and the probe shapes unchanged.
- `0005-vulkan-chunked-f16-accumulation-in-mul_mm-without-coopmat.patch`: without matrix cores, f16-weight mul_mm
  (f16 x f32 linears, f16 x f16 im2col convs) accumulates in f16 over the whole K dimension. The f16 sums now cover one
  K block (BK = 32) and are added, clamped to the f16 range, into f32 sums after every block. NMSE against the CPU at
  SDXL/SD1.5 UNet shapes on a Vega 8: 4.4e-5 (k 2048) .. 2.4e-4 (k 11520) -> 7e-7 at every k; mul_mm time -3 .. +10 %
  (full f32 accumulation: +14 .. +59 %). Same change as the companion llama.cpp fork.
- `0006-vulkan-GGML_VK_F32ACC-forces-f32-accumulation-in-mul_mm.patch`: `GGML_VK_F32ACC=1` makes mul_mm/mul_mm_id use
  the f32-accumulation pipelines even where f16 accumulation is allowed; the reference for precision measurements
  (0 or unset: default). Same as the companion llama.cpp fork.
- `0007-vulkan-bounded-spin-in-ggml_vk_wait_for_fence-then-block.patch`: the final fence wait busy-polls; the
  almost-ready fence only covers the first 80 % of a graph's nodes, so when the last nodes are the expensive ones
  (diffusion VAE decoders: full-resolution up blocks) one CPU core spun at 100 % for 10-60 s per image (CPU profile:
  ~90 % in `ggml_vk_wait_for_fence`). It now spins at most ~1 ms and then blocks in `waitForFences`. Radeon Vega 7:
  speed and images unchanged (bit-identical, same times), the core stays idle (0-2 % instead of 100 %).
