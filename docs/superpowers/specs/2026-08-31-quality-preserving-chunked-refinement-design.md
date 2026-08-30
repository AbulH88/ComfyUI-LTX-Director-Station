# Quality-Preserving Chunked 2x Refinement Design

## Goal

Allow a full multi-group LTX Director timeline to complete the 2x latent refinement and 4K delivery pipeline without constructing positional embeddings for the entire long video at once. Preserve the existing model, resolution, sigma schedule, sampling steps, VAE settings, RTX ULTRA settings, prompt timing, frame count, and final single-video output.

## Selected Approach

Refine the 2x latent in temporal windows aligned to the Director prompt groups. Each window includes 32 pixel frames of neighboring context where available. The implementation discards overlap-edge output rather than blending finished pixels, then concatenates only stable center regions.

This adds overlap computation but does not reduce resolution or sampling quality. Expected refinement-stage overhead is approximately 15–30 percent. Director generation time is unchanged.

## Chunk Planning

- Read the prompt-group boundaries and exact distributed latent lengths produced by PromptRelay.
- Convert the 32-pixel-frame overlap to the model's temporal latent stride.
- Build one core window per prompt group.
- Extend each core window left and right by the overlap, clamped to the full latent range.
- Preserve the first and last timeline edges exactly.
- Verify before sampling that the non-overlapped core windows cover every latent frame exactly once, with no gaps or duplicates.

If timeline metadata is absent, fall back to fixed-size core windows that obey the same temporal stride and overlap rules.

## PromptRelay Alignment

The full-timeline PromptRelay model patch cannot be reused unchanged for a sliced latent because its query-frame indices begin at the full video's origin.

PromptRelay will therefore retain a small, serializable refinement specification on its patched model clone:

- architecture identifier;
- token ranges for global and local prompts;
- distributed full-timeline latent segment lengths;
- epsilon and relay options.

For each chunk, the upscaler will rebuild the PromptRelay mask with chunk-local frame coordinates while preserving the original global timeline positions. Local prompt influence inside every retained core frame must match the unchunked mask mathematically. Overlap frames receive the same prompt weighting they would have received in the full timeline.

The conditioning embeddings themselves remain unchanged; only the query-to-token temporal penalty mask is rebuilt for the current window.

## Deterministic Noise

Generate the refinement noise once for the complete doubled latent using the selected seed. Keep that noise on CPU when practical. Each chunk receives the exact temporal slice corresponding to its global position.

This prevents repeated chunk-local noise patterns and guarantees that overlapping regions use identical noise values. No seed changes are introduced between chunks.

## Refinement and Assembly

For each planned chunk:

1. Slice video latent, audio latent, and deterministic noise at matching global temporal coordinates.
2. Apply the chunk-local PromptRelay model patch.
3. Run the existing three-sigma `SamplerCustomAdvanced` refinement unchanged.
4. Separate video and audio latent outputs when applicable.
5. Retain only the chunk's non-overlapped core latent frames.
6. Move retained output to CPU or the lowest-memory safe device.
7. Release chunk temporaries and clear VRAM before the next chunk.

After all chunks finish, concatenate retained latent cores in timeline order. The resulting refined latent must have exactly the same temporal length as the original doubled latent.

There is no pixel-space crossfade and no interpolation. Chunk edge samples exist only to provide context and are discarded.

## Decode and Delivery

- Feed the assembled refined latent into the existing tiled VAE decode ladder.
- Keep low-VRAM temporal/spatial decode behavior unchanged.
- Run RTX Video Super Resolution at the existing ULTRA quality and multiplier.
- Preserve the existing audio path and final single-video output.

If assembling the full refined latent still creates unacceptable memory pressure, concatenate retained cores on CPU and stream temporal slices into the existing tiled decoder without changing decoded frame values.

## Controls

Add optional controls to the 4K upscale node:

- `chunked_refinement`: boolean, default enabled for long timelines.
- `refine_overlap_frames`: integer, default 32, snapped to the LTX temporal stride.
- `refine_chunk_mode`: `prompt groups` by default, with `fixed` as metadata-free fallback.

Short timelines that fit safely may disable chunked refinement and retain the current monolithic path.

## Progress and Recovery

- Report `Refining chunk N/M` through both logs and Director progress events.
- Log global/core/window latent ranges for every chunk.
- Log CUDA allocated/reserved memory before and after each chunk cleanup.
- On a recoverable OOM, retry the affected window with its core split in half while retaining the same overlap and global noise coordinates.
- A fatal process abort cannot be caught; conservative automatic chunk sizing must keep each initial window below the already-proven single-group workload.

## Quality Guarantees and Limits

The implementation preserves all explicit quality settings. Stable center frames receive the same model, conditioning, noise values, resolution, and sampler schedule as the equivalent region of a conceptual full pass.

Exact bit-for-bit equality with a successful monolithic pass cannot be promised because temporal self-attention outside each overlap is intentionally unavailable. A 32-frame overlap provides approximately 1.33 seconds of neighboring pixel-frame context at 24 fps. Visual acceptance requires no detectable seam, brightness jump, texture discontinuity, or motion hitch at retained joins.

## Verification

1. Unit-test chunk planning for gaps, duplication, stride alignment, short final groups, and single-group timelines.
2. Unit-test PromptRelay mask remapping against slices of a full mask for representative boundaries.
3. Unit-test global deterministic noise slices for equality in overlapping coordinates.
4. Confirm assembled refined latent length exactly equals the input latent length.
5. Compare a short workflow rendered monolithically and chunked using identical settings and seed.
6. Inspect difference images and temporal seam frames; retained interiors should remain visually equivalent and joins must show no visible discontinuity.
7. Run the eight-group 1,713-frame project timeline and confirm each refinement chunk completes without a positional-embedding abort.
8. Confirm final frame count, FPS, dimensions, audio duration, and one-video export remain correct.

## Files in Scope

- `vendor/prompt_relay.py` and/or `vendor/ltx_director.py`: retain and rebuild PromptRelay temporal metadata safely.
- `upscale.py`: chunk planning, deterministic global noise, chunk refinement, cleanup, assembly, controls, and progress.
- Focused tests for chunk planning, mask remapping, noise slicing, and assembly.
- Example workflow serialization only if the new optional controls require explicit saved values.

No changes will be made to image selection, prompt text, guide strength, first-pass Director sampling, VAE quality settings, RTX quality, or unrelated timeline UI behavior.
