# LTX Director Station

The LTX 2.5 Director pipeline with a **MiniMax-H3-Director style interface** — stacked
prompt-group cards, per-group seconds, guide strength, and a live run-status line.

This pack is **self-contained**. Drop the folder into `ComfyUI/custom_nodes/` on any
machine and it works on its own — the original `LTX-2.5-Director` pack does not need
to be installed.

![node](https://img.shields.io/badge/ComfyUI-custom%20node-blue) ![licence](https://img.shields.io/badge/licence-GPL--3.0-green)

## Install

```
git clone https://github.com/AbulH88/ComfyUI-LTX-Director-Station.git
```

into your `ComfyUI/custom_nodes/` folder.

Then restart ComfyUI. No extra Python dependencies.

## Nodes

| Node | Purpose |
|---|---|
| **LTX Director Station (All-in-One)** | The whole pipeline in one node, with the H3-style timeline UI. This is the one you want. |
| **LTX Director Station Upscale (4K)** | Second pass: latent x2 -> refine -> tiled decode -> RTX VSR x2. Wire it to the All-in-One node. |
| **LTX Station Video Upscale (4K, from images)** | Same 4K chain, but entered from *images* - so it upscales output from the MiniMax H3 Director, a video loader, or any other source. |
| LTX Director Station (H3 style) | The plain director, for wiring a graph by hand. |
| LTX Director Guide (Station) | Applies guides/keyframes to conditioning. |
| LTX Director Crop Guides (Station) | Crops guide frames back off the latent. |
| Clean Latent Slice (Station) | Latent slicing helper. |
| LTX Chunk Writer / Assembler (Station) | Long-form chunked rendering. |

All node ids carry a `Station` suffix, so this pack can be installed **alongside** the
original LTX-2.5-Director without any id collisions.

## The interface

The director node shows:

* **Timeline settings** — FPS, width, height, resize method
* **Run status** — `3 prompt groups · 30s → 720f @ 24fps · 1376×768`
* **`+ Add prompt group`** — stacked cards, each with its own **Seconds**, **Guide**
  strength, prompt textarea and Delete button
* **Global prompt** at the bottom

Cards write directly into the widgets the Python node reads (`local_prompts`,
`segment_lengths`, `guide_strength`, and the frame/second render window), so a graph
built with the original node is read back correctly.

### What it deliberately does not have

No `cfg` / `steps` / `sampler` sliders. Unlike MiniMax H3 — which samples inside its
node — LTX samples in the graph (Stage 1 / Stage 2 nodes). Drawing those controls here
would give you dead widgets, so they stay where they actually work.

## Example workflow

`example_workflows/LTX_Director_Station_4K.json` is a pre-wired graph that goes
from an empty timeline to a 4K video file. Drag it onto the ComfyUI canvas.

```
UNETLoader / CLIPLoader / VAELoader x2 / LatentUpscaleModelLoader
        |
  LTX Director Station (All-in-One)      <- render small, timeline UI here
        |  video_latent, audio_latent, positive, negative, model
  LTX Director Station Upscale (4K)      <- latent x2, refine, decode, RTX x2
        |
  CreateVideo -> SaveVideo
```

**First run**

1. In the Director's timeline, add a prompt group: type a prompt, and add an
   image if you want image-to-video.
2. Leave `output_size` at **2.8K** for the first test - it is the fastest way to
   confirm the chain runs. Switch to **4K** once it does.
3. Queue.

The console prints every phase, so you can see where time goes:

```
[LTX Station AIO] Encoding prompts and guides (0/4)
[LTX Station AIO] Applying guides             (1/4)
[LTX Station AIO] Sampling                    (2/4)
[LTX Station AIO] Decoding frames             (3/4)
[LTX Station AIO] Done                        (4/4)
[LTX Station Upscale] Upscaling latent x2     (0/4)
[LTX Station Upscale] Refining at 2x          (1/4)
[LTX Station Upscale] Decoding frames         (2/4)
[LTX Station Upscale] RTX Super Resolution    (3/4)
[LTX Station Upscale] finished: 129 frame(s) at 3840x2176
```

The `decode:` line tells you which rung of the memory ladder was used, so a
fallback to tiling is visible rather than silent.

**Output sizes** (16:9; aspect comes from the timeline UI, so portrait and
square work from the same setting)

| output_size | renders at | final |
|---|---|---|
| 2.8K | 704x384 | 2816x1536 |
| 3.5K | 864x480 | 3456x1920 |
| **4K** | **960x544** | **3840x2176** |
| 5K | 1216x688 | 4864x2752 |

Nothing is generated at 4K: the model renders small, the latent is doubled and
refined, and RTX Video Super Resolution does the final 2x. That is why a 32 GB
card can produce 4K at all.

**Models required** - the usual LTX 2.5 set (transformer, Gemma4 text encoder,
video VAE, audio VAE) plus `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`
in a `latent_upscale_models` folder. The final 2x step needs an NVIDIA RTX VSR
node pack; without one the chain still completes and stops at 1920x1088.
The four loader nodes in the example point at the filenames used on the
machine it was built on, so re-pick each one from your own dropdown.

**If VRAM is tight** - turn on `low_vram` on the Director, or turn off
`rtx_super_resolution` on the Upscale node.

## Upscaling video from another model (e.g. MiniMax H3)

`LTX Director Station Upscale (4K)` starts from a latent, so it only works with
our own director. To upscale frames from anything else, use **LTX Station Video
Upscale (4K, from images)**.

Wire the source's outputs straight in:

| MiniMax H3 Director | -> | LTX Station Video Upscale |
|---|---|---|
| `images` | -> | `images` |
| `audio`  | -> | `audio` (needs `audio_vae` too) |
| `fps`    | -> | `frame_rate` |

It also needs the LTX 2.5 `model`, `clip`, `vae` and `upscale_model` - the LTX
transformer, **not** the source model's.

Two things worth understanding:

* **You have to type a prompt on this node.** The refine pass runs in LTX latent
  space, and a foreign model's conditioning is meaningless there - H3's director
  does not even expose one, it outputs images and audio only. So the node builds
  fresh LTX conditioning from the `prompt` field. A short description of the shot
  is enough; leave it empty for an unguided polish.
* **It is slightly lossier than the latent path.** Frames are decoded by one
  model and re-encoded by the other. That is inherent to crossing models. When
  the source is our own director, use the latent node instead.

`example_workflows/H3_to_LTX_4K.json` is a pre-wired version of exactly this:
the H3 Director rendering at 864x480, upscaled to 3456x1920. It needs the
MiniMax H3 Director pack installed as well as this one.

Internally it is `VAEEncode` -> `CLIPTextEncode` x2 -> `LTXVConditioning`
(-> `LTXVAudioVAEEncode` for audio), then it hands off to the latent node, so
the upsample / refine / decode / RTX chain exists in exactly one place.

## Licence and attribution

**GPL-3.0.** See [`LICENSE`](LICENSE).

### The timeline interface

The editor UI (`js/minimax_*.js`, 20,973 lines) is vendored from
[AIMixer/ComfyUI_MiniMaxH3_Director](https://github.com/AIMixer/ComfyUI_MiniMaxH3_Director),
licensed **Apache-2.0** — see [`LICENSE-MiniMaxH3-Apache-2.0`](LICENSE-MiniMaxH3-Apache-2.0).
Apache-2.0 is compatible with this pack's GPL-3.0.

Changes made to those files:

1. The node predicate now matches `LTXDirectorStationAIO` instead of
   `MiniMaxH3Director` / `ComfyMiniMaxH3Director`.
2. Extension ids renamed to `LTX.DirectorStation.H3UI` / `.H3Refine` so the pack
   can be installed alongside the original without ComfyUI dropping one of them
   as a duplicate registration.
3. Nothing else — the editor itself is unmodified.

`routes.py` re-implements the `/minimax/director/*` endpoints the editor calls
(`list_input_media`, `upload_chunk`, `image_b64`) so this pack is standalone.
MiniMax-only endpoints (LLM prompt enhancement, PySceneDetect shot detection,
H3's first-pass cache, reference-audio extraction) return a clear "unsupported"
response instead, because they have no LTX equivalent. Routes are only claimed if
nothing else has registered them, so both packs can coexist.

**Where H3 features do not map:** `task_type` (r2v/fl2v/v2v), `refine`,
`shift_audio` and the prompt-enhancer controls are MiniMax concepts. They appear
in the interface but do not affect LTX generation.

The Python under [`vendor/`](vendor) is vendored from:

* [CGlide/LTX-2.5-Director](https://github.com/CGlide/LTX-2.5-Director) (GPL-3.0)
* which builds on [WhatDreamsCost's LTX Director](https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI)

All credit for the LTX director pipeline belongs to those authors.

### Changes from upstream (GPL-3.0 §5)

1. `vendor/*.py` are **byte-identical** copies of upstream — no edits were made to them.
2. HTTP route registration is de-duplicated at import time by `__init__.py`
   (`_DedupRoutes`), so this pack can coexist with an installed copy of the original
   instead of aiohttp raising on duplicate route paths.
3. Node ids/display names are given a `Station` suffix via thin subclasses that change
   only schema identity — generation behaviour is upstream's, untouched.
4. New front-end `js/station.js` provides the H3-style panel.
5. `js/guide.js` is adapted from upstream's `ltx_director_guide.js`; only the targeted
   node id differs.

To update the vendored pipeline, copy fresh `.py` files from upstream into `vendor/`.
Because they are unmodified, this is a straight file replacement.
