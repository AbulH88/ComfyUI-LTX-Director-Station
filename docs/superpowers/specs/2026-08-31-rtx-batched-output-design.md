# RTX streaming output design

## Problem

The NVIDIA RTX node allocates an output tensor for the entire 4K timeline. An
80-second result can exceed available RAM even though GPU inference itself is
batched. Converting batched results to `uint8` and returning them through an
IMAGE output is not valid because ComfyUI's Create Video path expects normalized
floating-point frames; this caused solarized colors in the first test.

## Design

The upscale node will process RTX Video Super Resolution in bounded batches
(`rtx_batch_size`, default 16). Every completed batch will be converted using the
same SDR color range expected by ComfyUI and immediately written to a temporary
H.264 MP4. No complete 4K IMAGE tensor will be assembled.

The node will return a native ComfyUI VIDEO object backed by that temporary file,
plus frame rate and frame count. The VIDEO output connects directly to Save Video.
The previous Create Video node is bypassed for RTX streaming output. Audio is
decoded once and muxed into the temporary video before it is returned.

For compatibility, disabling RTX streaming retains the existing IMAGE output path
for short tests and non-RTX operation. The example 4K workflow will be updated to
show both routes clearly.

## Memory and quality

Only the source 2x frames, one RTX batch, and encoder buffers remain resident.
RTX inference uses the selected quality preset unchanged. Encoding uses standard
SDR H.264 with explicit color conversion and a high-quality constant-rate-factor
setting. There is one encoding generation, equivalent to the normal Save Video
path, so no extra lossy transcode is introduced.

## Failure handling

The temporary file is finalized only after all video frames and audio have been
written. On RTX or encoder failure, the node reports the failing batch and removes
the incomplete temporary output. Batch size remains user-configurable from 2 to
64 frames.

## Verification

First test a 30-second timeline at batch size 16. Confirm normal colors, correct
duration, 24 fps, synchronized audio, expected 4K dimensions, bounded VRAM/RAM,
and visible RTX batch progress. Only then attempt the full 80-second run.
