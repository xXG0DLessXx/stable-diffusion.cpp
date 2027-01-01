# Patches for the bundled ggml

Applied on top of the `ggml` submodule at build time (`docker/Dockerfile.vulkan` does this). To apply by hand
from the repository root:

    for p in patches/ggml/*.patch; do git apply -p1 --directory=ggml "$p"; done

The patches are commits (each message carries the details and measurements); since 2027-01-01 they are folded into
four topics (the earlier seven plus the new warp split; the combined result is byte-identical to applying the old
set plus that change).

- `0001-vulkan-GCN-scalar-flash-attention-layouts-per-head-s.patch`: scalar flash-attention layouts for AMD GCN
  (wave64): head size 512 d_split 16 (the default spilled ~1100 VGPRs, ran at ~6 % of peak and gave wrong results on
  RADV; llama.cpp gemma-4 KLD 0.04 -> 0.000000), 256: 8 rows, 128: d_split 16, 64: 16 rows over 4 row groups; and
  in the head size 128 layout the d_split lanes split the softmax work (reduce-scatter of the scores, max/exp once
  per score). SDXL VAE mid-block attention 3.9x, SDXL UNet self-attention +12 %, Anima DiT self-attention
  248 -> 155 ms on a Vega 8. Since 2027-01-01 head size 128 with fewer than 1024 KV columns (cross-attention to
  the text encoder) also uses that layout: Anima cross-attention 34.1 -> 23.0 ms (edits 71.3 -> 46.8 ms), image
  PSNR 45.2 dB to before (reduction order). The layouts are the same as in the companion llama.cpp fork.
- `0002-vulkan-GCN-iGPUs-large-f16-matmul-tile-chosen-by-wor.patch`: on GCN iGPUs (uma, RADV) the 128x128 mul_mm
  tile for f16 weights x f32 activations where it is faster than 64x64 (`ggml_vk_gcn_f16_large_tile()`: k % 128 == 0
  and enough work per output tile, fitted on 1423 shapes, sum within 1.2 % of the best tile per shape; never for
  f16 x f16 im2col convolutions or sd.cpp's conv probe). The tile uses the warp split 64 x 128 with WMITER 4 x TM 2
  (2027-01-01): same outputs per thread and summation order (bit-identical), Anima linears -5..-7 %, edit shapes
  -5..-12 %, SDXL linears up to -7 %; Anima 768x1344 sampling 164.4 -> 158.4 s on a Vega 8, pixel-identical.
- `0003-vulkan-mul_mm-without-matrix-cores-chunked-f16-accum.patch`: without matrix cores the f16-weight mul_mm sums
  one K block (BK 32) in f16 and adds it into f32 sums after every block (NMSE vs CPU 4.4e-5 .. 2.4e-4 -> 7e-7 at UNet
  shapes, mul_mm -3 .. +10 %); `GGML_VK_F32ACC=1` forces the f32-accumulation pipelines as a precision reference.
  Same as the companion llama.cpp fork.
- `0004-vulkan-bounded-spin-in-ggml_vk_wait_for_fence-then-b.patch`: the final fence wait spins at most ~1 ms and
  then blocks in `waitForFences` (one CPU core spun at 100 % for 10-60 s per image through VAE decodes); speed and
  images unchanged.

With all four, this ggml passes `test-backend-ops` MUL_MAT 2968/2968, FLASH_ATTN_EXT 6188/6188, CONV_2D 2013/2013 and
IM2COL 115/115 on a Vega 8.
