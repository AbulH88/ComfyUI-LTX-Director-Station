"""
LTX Director Station Upscale (4K) — the upscale half of the pipeline in one node.

Reproduces the "Sampler - Second Pass Upscale" + "Decode" groups of the
LTX 2.5 Master workflow, which is how 4K is actually reached:

    video_latent
      -> LTXVLatentUpsampler          (x2 in latent space, needs upscale_model)
      -> LTXVImgToVideoInplace        (re-anchor the reference image; optional)
      -> LTXVConcatAVLatent
      -> CFGGuider / KSamplerSelect / ManualSigmas / RandomNoise
         -> SamplerCustomAdvanced     (short refine pass, default 4 sigmas)
      -> LTXVSeparateAVLatent
      -> VAEDecodeTiled               (992 / 64 / 128 / 32 - Master settings)
      -> RTXVideoSuperResolution      (x2 ULTRA)  ->  4K
      -> LTXVAudioVAEDecode           (audio passed straight through)

Nothing here is generated at 4K: the model renders small, the latent is doubled
and refined, and NVIDIA's RTX Video Super Resolution does the final 2x. That is
why a 32 GB card can produce 4K at all.

Wire it straight to LTX Director Station (All-in-One) using that node's
video_latent / audio_latent / positive / negative / model outputs.
"""

import gc
import logging

import comfy.samplers
from comfy_api.latest import io

from .aio import _cleanup_vram, _is_oom, _nodes

log = logging.getLogger(__name__)

# Master workflow's proven decode settings for ~1408x1024.
DECODE_TILE = 992
DECODE_OVERLAP = 64
DECODE_TEMPORAL = 128
DECODE_TEMPORAL_OVERLAP = 32


def _cuda_memory_mb():
    """Best-effort CUDA allocation snapshot; unavailable CUDA is not an error."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return (
            torch.cuda.memory_allocated() / (1024 * 1024),
            torch.cuda.memory_reserved() / (1024 * 1024),
        )
    except Exception:
        return None


def _stage_cleanup(stage: str, enabled: bool, unload_models: bool = True) -> None:
    """Release dead references/models at a safe pipeline stage boundary."""
    if not enabled:
        log.info("[LTX Station Upscale] cleanup %s: disabled", stage)
        return
    before = _cuda_memory_mb()
    gc.collect()
    _cleanup_vram(unload_models=unload_models)
    after = _cuda_memory_mb()
    if before is not None and after is not None:
        log.info(
            "[LTX Station Upscale] cleanup %s: unload=%s, "
            "CUDA %.0f/%.0f MB -> %.0f/%.0f MB (allocated/reserved)",
            stage, unload_models, before[0], before[1], after[0], after[1],
        )
    else:
        log.info("[LTX Station Upscale] cleanup %s: unload=%s", stage, unload_models)


def build_upscale(execute_node, unpack):

    class LTXDirectorStationUpscale(io.ComfyNode):

        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="LTXDirectorStationUpscale",
                display_name="LTX Director Station Upscale (4K)",
                category="LTX Director Station",
                description=(
                    "Second-pass latent upscale + refine + tiled decode + RTX Video "
                    "Super Resolution, in one node. Connect the video_latent / "
                    "audio_latent / positive / negative / model outputs of "
                    "'LTX Director Station (All-in-One)'. Generate small (e.g. 704x512) "
                    "and let this node take it to 4K - that is how the LTX 2.5 Master "
                    "workflow does it, and why it fits in VRAM."
                ),
                inputs=[
                    io.Model.Input("model"),
                    io.Latent.Input("video_latent"),
                    io.Conditioning.Input("positive"),
                    io.Conditioning.Input("negative"),
                    io.Vae.Input("vae", display_name="video_vae",
                                 tooltip="Same video VAE used by the director."),
                    io.Custom("LATENT_UPSCALE_MODEL").Input(
                        "upscale_model",
                        tooltip="ltx-2.5-latent-spatial-upscaler-x2-*. Doubles the "
                                "latent before the refine pass.",
                    ),
                    io.Latent.Input("audio_latent", optional=True),
                    io.Vae.Input("audio_vae", optional=True, display_name="audio_vae"),
                    io.Image.Input(
                        "ref_image", optional=True,
                        tooltip="Optional. Re-anchors the first frame to your source "
                                "image during the refine pass (LTXVImgToVideoInplace).",
                    ),
                    io.Float.Input("frame_rate", default=24.0, min=1.0, max=240.0,
                                   optional=True),

                    io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF,
                                 control_after_generate=True),
                    io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1),
                    io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS,
                                   default="euler_ancestral"),
                    io.String.Input(
                        "sigmas", default="0.85, 0.7250, 0.4219, 0.0",
                        tooltip="Refine schedule. Short by design - this is a polish "
                                "pass on an already-formed video, not a fresh render.",
                    ),
                    io.Float.Input(
                        "ref_strength", default=1.0, min=0.0, max=1.0, step=0.05,
                        optional=True, tooltip="Strength of the ref_image re-anchor.",
                    ),

                    io.Boolean.Input(
                        "rtx_super_resolution", default=True, optional=True,
                        tooltip="Final 2x with NVIDIA RTX Video Super Resolution. "
                                "This is the step that reaches 4K. Needs an RTX GPU "
                                "and comfyui_nvidia_rtx_nodes; skipped with a warning "
                                "if unavailable.",
                    ),
                    io.Combo.Input("rtx_quality", options=["ULTRA", "HIGH", "MEDIUM", "LOW"],
                                   default="ULTRA", optional=True),
                    io.Float.Input("rtx_multiplier", default=2.0, min=1.0, max=4.0, step=0.5,
                                   optional=True),
                    io.Boolean.Input(
                        "unload_between_stages", default=True, optional=True,
                        tooltip="Explicitly unload inactive models and clear CUDA cache "
                                "between latent upscale, 2x refinement, final decode, and "
                                "RTX super resolution. Recommended for long timelines.",
                    ),
                ],
                outputs=[
                    io.Image.Output(display_name="images"),
                    io.Audio.Output(display_name="audio"),
                    io.Float.Output(display_name="frame_rate"),
                    io.Int.Output(display_name="frame_count"),
                ],
                hidden=[io.Hidden.unique_id],
            )

        # ------------------------------------------------------------------
        @staticmethod
        def _exec(node_class, **kw):
            """Handle nodes whose `execute` is an instance method, not a classmethod."""
            import inspect
            fn = getattr(node_class, "execute", None)
            if fn is not None:
                if inspect.ismethod(fn):
                    return fn(**kw)
                return node_class().execute(**kw)
            return execute_node(node_class, **kw)

        @classmethod
        def _run(cls, node_id, **kw):
            node_cls = _nodes().get(node_id)
            if node_cls is None:
                raise RuntimeError(
                    f"[LTX Station Upscale] required node '{node_id}' is not available")
            return unpack(cls._exec(node_cls, **kw))

        @staticmethod
        def _progress(node_id, phase, label, value, total):
            if not node_id:
                return
            try:
                from server import PromptServer
                srv = PromptServer.instance
                if srv:
                    srv.send_sync("minimax_director_progress", {
                        "node_id": str(node_id), "segment": 1, "segment_total": 1,
                        "timeline_segment": 1, "timeline_segment_total": 1,
                        "partial_run": False, "phase": phase, "phase_label": label,
                        "phase_value": value, "phase_max": total,
                        "overall_value": value, "overall_max": total,
                        "remaining_segments": 0,
                    }, srv.client_id)
            except Exception as exc:  # pragma: no cover
                log.debug("[LTX Station Upscale] progress skipped: %s", exc)
            log.info("[LTX Station Upscale] %s (%s/%s)", label, value, total)

        # ------------------------------------------------------------------
        @classmethod
        def execute(cls, model, video_latent, positive, negative, vae, upscale_model,
                    audio_latent=None, audio_vae=None, ref_image=None, frame_rate=24.0,
                    seed=42, cfg=1.0, sampler_name="euler_ancestral",
                    sigmas="0.85, 0.7250, 0.4219, 0.0", ref_strength=1.0,
                    rtx_super_resolution=True, rtx_quality="ULTRA", rtx_multiplier=2.0,
                    unload_between_stages=True,
                    **_ignored) -> io.NodeOutput:

            node_id = getattr(getattr(cls, "hidden", None), "unique_id", None)

            # 1. Double the latent.
            cls._progress(node_id, "upscale", "Upscaling latent x2", 0, 4)
            _stage_cleanup("before latent upscale", bool(unload_between_stages),
                           unload_models=True)
            up = cls._run("LTXVLatentUpsampler", samples=video_latent,
                          upscale_model=upscale_model, vae=vae)[0]

            # 2. Re-anchor the reference image, if one was given.
            if ref_image is not None:
                try:
                    up = cls._run("LTXVImgToVideoInplace", vae=vae, image=ref_image,
                                  latent=up, strength=float(ref_strength), bypass=False)[0]
                except Exception as exc:
                    log.warning("[LTX Station Upscale] ref_image re-anchor skipped: %s", exc)

            # The doubled latent is independent of the original input. Drop the
            # original and the upscaler handle before staging the 20 GB refiner.
            del video_latent, upscale_model
            _stage_cleanup("before 2x refinement", bool(unload_between_stages),
                           unload_models=True)

            # 3. Short refine pass over the doubled latent.
            cls._progress(node_id, "sample", "Refining at 2x", 1, 4)
            if audio_latent is not None:
                av = cls._run("LTXVConcatAVLatent",
                              video_latent=up, audio_latent=audio_latent)[0]
            else:
                av = up

            guider = cls._run("CFGGuider", model=model, positive=positive,
                              negative=negative, cfg=float(cfg))[0]
            sampler = cls._run("KSamplerSelect", sampler_name=sampler_name)[0]
            sig = cls._run("ManualSigmas", sigmas=str(sigmas))[0]
            noise = cls._run("RandomNoise", noise_seed=int(seed))[0]
            sampled = cls._run("SamplerCustomAdvanced", noise=noise, guider=guider,
                               sampler=sampler, sigmas=sig, latent_image=av)[0]

            if audio_latent is not None:
                vid_lat, aud_lat = cls._run("LTXVSeparateAVLatent", av_latent=sampled)[:2]
            else:
                vid_lat, aud_lat = sampled, None

            # These objects are refinement-only and otherwise keep model/tensor
            # references alive through the much larger VAE decode.
            del guider, sampler, sig, noise, sampled, av, up

            # 4. Decode. Same escalation idea as the director: the transformer is
            #    still resident and a 2x latent is large, so free it first.
            cls._progress(node_id, "decode", "Decoding frames", 2, 4)
            _stage_cleanup("before final decode", bool(unload_between_stages),
                           unload_models=True)

            def _decode(temporal):
                return cls._run("VAEDecodeTiled", samples=vid_lat, vae=vae,
                                tile_size=DECODE_TILE, overlap=DECODE_OVERLAP,
                                temporal_size=temporal,
                                temporal_overlap=DECODE_TEMPORAL_OVERLAP)[0]

            images, err = None, None
            for temporal in (DECODE_TEMPORAL, 64, 32, 16):
                try:
                    log.info("[LTX Station Upscale] decode: tiled %d / temporal %d",
                             DECODE_TILE, temporal)
                    images = _decode(temporal)
                    break
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    err = exc
                    log.warning("[LTX Station Upscale] decode OOM at temporal %d.", temporal)
                    _cleanup_vram(unload_models=True)
            if images is None:
                raise err

            # 5. RTX Video Super Resolution -> 4K.
            if rtx_super_resolution:
                cls._progress(node_id, "rtx", "RTX Super Resolution", 3, 4)
                # Decoding is complete; the refined latent and VAE do not need
                # to remain resident while RTX VSR processes the image batch.
                del vid_lat
                _stage_cleanup("before RTX super resolution",
                               bool(unload_between_stages), unload_models=True)
                if _nodes().get("RTXVideoSuperResolution") is None:
                    log.warning("[LTX Station Upscale] RTXVideoSuperResolution not "
                                "installed (comfyui_nvidia_rtx_nodes) - returning the "
                                "2x result without the final upscale.")
                else:
                    # Two different packs publish this node id, with different
                    # signatures. Try the one shipped with comfyui_nvidia_rtx_nodes
                    # first: there resize_type is a DynamicCombo, so it arrives as
                    # a dict carrying the selected option AND its fields -- passing
                    # a bare string is what produced "string indices must be
                    # integers". comfyui-rtx-simple instead takes flat
                    # scale/quality/deblur kwargs.
                    variants = (
                        ("nvidia_rtx_nodes", dict(
                            resize_type={"resize_type": "scale by multiplier",
                                         "scale": float(rtx_multiplier)},
                            quality=str(rtx_quality))),
                        ("rtx-simple", dict(
                            scale=float(rtx_multiplier),
                            quality=str(rtx_quality), deblur="OFF")),
                    )
                    last = None
                    for label, kw in variants:
                        try:
                            images = cls._run("RTXVideoSuperResolution",
                                              images=images, **kw)[0]
                            last = None
                            break
                        except TypeError as exc:
                            # Wrong pack for this signature - try the next shape.
                            last = exc
                        except Exception as exc:
                            last = exc
                            break
                    if last is not None:
                        log.warning("[LTX Station Upscale] RTX super resolution failed "
                                    "(%s) - returning the 2x result.", last)

            # 6. Audio straight through.
            audio = None
            if audio_vae is not None and aud_lat is not None:
                _stage_cleanup("before audio decode", bool(unload_between_stages),
                               unload_models=True)
                try:
                    audio = cls._run("LTXVAudioVAEDecode",
                                     samples=aud_lat, audio_vae=audio_vae)[0]
                except Exception as exc:
                    log.warning("[LTX Station Upscale] audio decode failed: %s", exc)

            try:
                frame_count = int(images.shape[0])
                h, w = int(images.shape[1]), int(images.shape[2])
                log.info("[LTX Station Upscale] finished: %d frame(s) at %dx%d",
                         frame_count, w, h)
            except Exception:
                frame_count = 0

            cls._progress(node_id, "finish", "Done", 4, 4)
            return io.NodeOutput(images, audio, float(frame_rate or 24.0), frame_count)

    return LTXDirectorStationUpscale
