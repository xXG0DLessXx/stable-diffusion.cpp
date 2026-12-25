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
