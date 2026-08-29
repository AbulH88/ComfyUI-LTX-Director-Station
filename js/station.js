/**
 * LTX Director Station — widget tidy-up
 * ====================================
 * The vendored MiniMax H3 editor (js/minimax_*.js) hides H3's own machine-only
 * widgets, but knows nothing about the LTX ones this node inherits. Without this
 * the node shows a wall of raw internals above the timeline (segment_lengths,
 * epsilon, guide_strength, custom_width, divisible_by, img_compression, ...) —
 * exactly what the H3 node does NOT look like.
 *
 * So collapse everything that is either
 *   - storage the timeline UI drives (timeline_data, local_prompts, ...), or
 *   - an LTX internal a user should not be poking at (epsilon, divisible_by, ...)
 *
 * leaving the controls H3 surfaces: seed / control_after_generate / cfg / steps /
 * sampler_name / scheduler / denoise, plus the audio toggles.
 *
 * (This file previously held a hand-built panel; the vendored H3 editor replaced
 * it, so only the tidy-up remains.)
 */

import { app } from "../../scripts/app.js";

const NODE_CLASS = "LTXDirectorStationAIO";

const HIDE = [
  // storage the timeline UI owns
  "timeline_data", "local_prompts", "segment_lengths", "guide_strength",
  "total_frames", "width", "height", "ref_max_size", "task_type",
  "global_prompt",
  // render window — the timeline owns this
  "start_second", "end_second", "duration_seconds",
  "start_frame", "end_frame", "duration_frames",
  "display_mode",
  // LTX internals
  "epsilon", "divisible_by", "img_compression",
  "custom_width", "custom_height", "resize_method",
  "reference_strength",
];

function hide(node, name) {
  const w = node.widgets ? node.widgets.find((x) => x.name === name) : null;
  if (!w || w._ldsHidden) return false;
  w._ldsHidden = true;
  w.hidden = true;
  if (!w.options) w.options = {};
  w.options.hidden = true;
  if (!window.LiteGraph || !window.LiteGraph.vueNodesMode) {
    w.computeSize = () => [0, -4];
    w.draw = () => {};
  }
  if (w.element) w.element.style.display = "none";
  return true;
}

// The Megapixels box no longer does anything on this node: output_size decides
// the render resolution and the timeline UI only supplies the aspect ratio.
// Hidden per-node (not via a global CSS rule) so an original MiniMax H3 Director
// on the same canvas keeps its own Megapixels field.
function hideMegapixels(node) {
  let hidden = false;
  for (const w of node.widgets || []) {
    const el = w.element;
    if (!el || !el.querySelector) continue;
    for (const sel of ['[data-r="out-mp-wrap"]', ".bd-out-mp-wrap"]) {
      for (const box of el.querySelectorAll(sel)) {
        if (box.style.display !== "none") {
          box.style.display = "none";
          hidden = true;
        }
      }
    }
  }
  return hidden;
}

// Mirror of OUTPUT_PRESETS in aio.py: preset label -> rendered long edge.
const OUTPUT_PRESETS = {
  "4K  (render 960 - matches the Master workflow)": 960,
  "3.5K  (render 864)": 864,
  "2.8K  (render 704 - lightest)": 704,
  "5K  (render 1216 - heavy)": 1216,
  "Use the timeline UI's resolution": 0,
};

const snap32 = (v) => Math.max(32, Math.round(v / 32) * 32);

/**
 * The H3 panel's "-> 1376x768" readout is its own figure and is NOT what this
 * node renders, which is confusing. Replace it with the real chain:
 *     -> 960x544  ->  4K 3840x2176
 * (render size, then what the Upscale node turns it into: x2 latent, x2 RTX).
 */
function showFinalSize(node) {
  const w = node.widgets ? node.widgets.find((x) => x.name === "output_size") : null;
  const base = w ? (OUTPUT_PRESETS[w.value] ?? 960) : 960;

  let aw = 0, ah = 0;
  try {
    const tdw = node.widgets.find((x) => x.name === "timeline_data");
    const td = tdw && tdw.value ? JSON.parse(tdw.value) : {};
    aw = Number(td.output?.width) || Number(td.width) || 0;
    ah = Number(td.output?.height) || Number(td.height) || 0;
  } catch (e) {}
  if (!aw || !ah) return false;

  let rw = aw, rh = ah;
  if (base > 0 && Math.max(aw, ah) !== base) {
    const s = base / Math.max(aw, ah);
    rw = snap32(aw * s); rh = snap32(ah * s);
  }
  const fw = rw * 4, fh = rh * 4;                 // x2 latent, x2 RTX
  const name = fw >= 3800 ? "4K" : fw >= 3400 ? "3.5K" : fw >= 2700 ? "2.8K" : `${fw}px`;
  const text = `→ render ${rw}×${rh}  →  ${name} ${fw}×${fh}`;

  let changed = false;
  for (const wid of node.widgets || []) {
    const el = wid.element;
    if (!el || !el.querySelector) continue;
    for (const box of el.querySelectorAll('[data-r="out-preview"]')) {
      if (box.textContent !== text) {
        box.textContent = text;
        box.style.color = "#4fff8f";
        box.title = "Rendered size, then the final size after LTX Director Station "
                  + "Upscale (4K) doubles it in latent space and again with RTX.";
        changed = true;
      }
    }
  }
  return changed;
}

function tidy(node) {
  let n = 0;
  for (const name of HIDE) if (hide(node, name)) n++;
  if (hideMegapixels(node)) n++;
  showFinalSize(node);
  if (n) {
    try {
      node.setDirtyCanvas?.(true, true);
      if (app.graph) app.graph.setDirtyCanvas(true, true);
    } catch (e) {}
  }
  return n;
}

app.registerExtension({
  name: "LTX.DirectorStation.WidgetTidy",
  async nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    // Widgets (and control_after_generate) attach across several ticks, and the
    // vendored editor mounts its DOM widget after that — sweep a few times.
    [0, 50, 200, 600, 1200, 2500, 5000].forEach((d) => setTimeout(() => {
      try { tidy(node); } catch (e) {}
    }, d));

    // The readout must follow aspect + preset changes, so refresh on a light timer.
    const timer = setInterval(() => {
      try {
        if (!node.graph) { clearInterval(timer); return; }
        showFinalSize(node);
      } catch (e) {}
    }, 1000);

    const orig = node.onConfigure;
    node.onConfigure = function () {
      const r = orig ? orig.apply(this, arguments) : undefined;
      setTimeout(() => { try { tidy(this); } catch (e) {} }, 0);
      return r;
    };
  },
});
