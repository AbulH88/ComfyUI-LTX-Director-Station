# LTX Director Station

The LTX 2.5 Director pipeline with a **MiniMax-H3-Director style interface** — stacked
prompt-group cards, per-group seconds, guide strength, and a live run-status line.

This pack is **self-contained**. Drop the folder into `ComfyUI/custom_nodes/` on any
machine and it works on its own — the original `LTX-2.5-Director` pack does not need
to be installed.

![node](https://img.shields.io/badge/ComfyUI-custom%20node-blue) ![licence](https://img.shields.io/badge/licence-GPL--3.0-green)

## Install

```
git clone <this-repo> ComfyUI/custom_nodes/LTX-Director-Station
```

Then restart ComfyUI. No extra Python dependencies.

## Nodes

| Node | Purpose |
|---|---|
| **LTX Director Station (H3 style)** | The director. H3-style card UI. |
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
