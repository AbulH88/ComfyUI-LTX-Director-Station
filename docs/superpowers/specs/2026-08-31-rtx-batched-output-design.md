# RTX batched output design

The final RTX Video Super Resolution stage processes a bounded number of frames
(`rtx_batch_size`, default 16) instead of passing the entire timeline to the RTX
node. Each completed batch is moved to CPU and quantized to standard 8-bit video
pixels before the next batch runs. The batches are concatenated only on CPU, so
GPU memory remains bounded and the workflow still returns the existing IMAGE,
AUDIO, FPS, and frame-count outputs for CreateVideo/SaveVideo.

The visual operation and RTX quality preset are unchanged; the 8-bit conversion
matches the normal SDR video encoding path and avoids the previous full-timeline
4K allocation.
