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
  128x128 mul_mm tile for f16 weights instead of 64x64; BK stays 16, so results are unchanged. f16 x f32 at 4032
  tokens on a Vega 8: 2048 x 2048 +42 %, k = 8192 (MLP down) 2.0x.
