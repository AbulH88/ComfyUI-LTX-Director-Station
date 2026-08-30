# Stage-Boundary VRAM Unloading Design

## Goal

Prevent long continuous LTX Director timelines from stalling or crashing when the pipeline transitions from Director generation and VAE decoding into latent upscaling, 2x LTXAV refinement, final VAE decoding, and RTX super resolution.

The optimization must preserve generated content and output quality. It changes model residency and tensor placement only; it does not change prompts, seeds, sampling parameters, guide strengths, VAE settings, or upscale quality.

## User Control

Add an `Unload between stages` boolean input to `LTX Director Station Upscale (4K)`.

- Default: enabled.
- Enabled: perform explicit CPU transfer, reference release, garbage collection, ComfyUI model unloading, and CUDA cache cleanup at safe stage boundaries.
- Disabled: preserve the current faster model-retention behavior for short tests.

## Stage Boundaries

### Director completion

After the Director has produced its final video latent and decoded preview frames/audio:

1. Ensure returned preview images and decoded audio tensors are stored on CPU.
2. Preserve the video latent, audio latent, conditioning, and model handles required by the downstream upscale node.
3. Release temporary tensors created during Director sampling and decoding.
4. Run Python garbage collection and clear CUDA caches.

The Director must not unload the model handle that is explicitly passed to the upscale node before the downstream node can use it.

### Before 2x refinement

After `LTXVLatentUpsampler` produces the doubled latent:

1. Release the original input latent and latent-upscaler temporaries when no longer needed.
2. Ask ComfyUI to unload models not required for refinement.
3. Clear CUDA caches.
4. Load and run the LTXAV refinement model.

The doubled latent and any audio latent needed for AV concatenation must remain valid.

### Before final decode

After refinement and AV separation:

1. Release sampler, noise, sigma, guider, concatenated AV latent, and other refinement-only references.
2. Explicitly unload the refinement model where ComfyUI permits it.
3. Clear CUDA caches.
4. Run the existing tiled VAE decode ladder unchanged.

### Before RTX super resolution

After final VAE decoding:

1. Move decoded images to CPU if the RTX node accepts CPU input; otherwise retain only the tensor required by that node.
2. Release VAE decode intermediates and unload the VAE where safe.
3. Clear CUDA caches.
4. Run RTX Video Super Resolution with the existing quality and multiplier settings.

## Logging

Each cleanup point must emit a concise log entry containing:

- stage name;
- whether aggressive unloading is enabled;
- allocated and reserved CUDA memory before cleanup;
- allocated and reserved CUDA memory after cleanup;
- whether ComfyUI model unloading was requested.

Failures to read memory statistics must not fail the render.

## Error Handling

- Cleanup failures are warnings unless continuing would leave a required tensor invalid.
- OOM retry behavior and the existing tiled-decode fallback ladder remain intact.
- Required tensors must never be deleted solely to lower reported VRAM.
- The optimization must work when CUDA is unavailable by treating CUDA-specific cleanup as a no-op.

## Verification

1. Syntax/import validation for modified Python files.
2. Confirm the new input appears with default enabled in ComfyUI object metadata.
3. Run a short single-group workflow with unloading enabled and disabled; compare frame count and output dimensions.
4. Run a multi-group continuous timeline and confirm logs show VRAM reduction before 2x refinement and before final decode.
5. Compare representative frames from enabled and disabled runs. Pixel-level differences caused solely by model unloading are not expected; visible composition, detail, color, and motion must remain equivalent.
6. Confirm no model or latent reference errors occur when the workflow cache is enabled.

## Files in Scope

- `aio.py`: safe CPU placement and cleanup at Director completion if required by inspection/testing.
- `upscale.py`: new control, stage-boundary cleanup, reference release, and memory logging.
- Example workflow JSON files: store the new default when needed for stable widget serialization.

No unrelated UI, prompt, timeline, sampler, or output-format behavior will be changed.
