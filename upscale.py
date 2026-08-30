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
import os
import subprocess
import uuid
import wave
from fractions import Fraction

import comfy.samplers
import comfy.nested_tensor
from comfy_api.latest import InputImpl, io

from .aio import _cleanup_vram, _is_oom, _nodes
from .chunk_refine import (
    plan_chunks, proportional_bounds, shifted_promptrelay_segments, slice_tensor_time,
)
from .vendor.prompt_relay import create_mask_fn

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


class _FixedNoise:
    def __init__(self, value):
        self.value = value
        self.seed = 0

    def generate_noise(self, _input_latent):
        return self.value


def _latent_slice(latent, start, end):
    result = dict(latent)
    result["samples"] = slice_tensor_time(latent["samples"], start, end)
    mask = latent.get("noise_mask")
    if mask is not None and not getattr(mask, "is_nested", False) and mask.ndim >= 5:
        result["noise_mask"] = slice_tensor_time(mask, start, end)
    else:
        result.pop("noise_mask", None)
    result.pop("batch_index", None)
    return result


def _latent_from_cores(cores):
    if not cores:
        return None
    return {"samples": __import__("torch").cat(
        [core["samples"].detach().cpu() for core in cores], dim=2)}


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
                    io.Int.Input("rtx_batch_size", default=16, min=2, max=64, step=2,
                                 optional=True,
                                 tooltip="Frames sent to RTX VSR at once. Results are "
                                         "converted to 8-bit CPU frames between batches "
                                         "to avoid a giant 4K GPU allocation. 16 is a "
                                         "good setting for 128 GB RAM."),
                    io.Boolean.Input(
                        "stream_rtx_video", default=True, optional=True,
                        tooltip="Write RTX batches directly to a temporary H.264 MP4 "
                                "and return it through the video output. Connect video "
                                "directly to Save Video; bypass Create Video.",
                    ),
                    io.Boolean.Input(
                        "unload_between_stages", default=True, optional=True,
                        tooltip="Explicitly unload inactive models and clear CUDA cache "
                                "between latent upscale, 2x refinement, final decode, and "
                                "RTX super resolution. Recommended for long timelines.",
                    ),
                    io.Boolean.Input(
                        "chunked_refinement", default=True, optional=True,
                        tooltip="Refine long timelines in overlapping prompt-group "
                                "windows. Preserves full quality and prevents enormous "
                                "full-timeline positional embeddings.",
                    ),
                    io.Int.Input(
                        "refine_overlap_frames", default=32, min=8, max=128, step=8,
                        optional=True,
                        tooltip="Pixel-frame context shared around each refinement "
                                "window. Edge results are discarded, not crossfaded.",
                    ),
                    io.Combo.Input(
                        "refine_chunk_mode", options=["prompt groups", "fixed"],
                        default="prompt groups", optional=True,
                    ),
                ],
                outputs=[
                    io.Image.Output(display_name="images"),
                    io.Audio.Output(display_name="audio"),
                    io.Float.Output(display_name="frame_rate"),
                    io.Int.Output(display_name="frame_count"),
                    io.Video.Output(display_name="video"),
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
                    rtx_batch_size=16,
                    stream_rtx_video=True,
                    unload_between_stages=True,
                    chunked_refinement=True, refine_overlap_frames=32,
                    refine_chunk_mode="prompt groups",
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

            # 3. Short refine pass over the doubled latent. Long timelines are
            # refined in prompt-group-aligned temporal windows. Overlap exists
            # only as model context; only each stable core is assembled.
            cls._progress(node_id, "sample", "Refining at 2x", 1, 4)
            sampler = cls._run("KSamplerSelect", sampler_name=sampler_name)[0]
            sig = cls._run("ManualSigmas", sigmas=str(sigmas))[0]
            noise_factory = cls._run("RandomNoise", noise_seed=int(seed))[0]

            full_av = (cls._run("LTXVConcatAVLatent", video_latent=up,
                                audio_latent=audio_latent)[0]
                       if audio_latent is not None else up)
            full_noise = noise_factory.generate_noise(full_av)
            video_total = int(up["samples"].shape[2])
            audio_total = (int(audio_latent["samples"].shape[2])
                           if audio_latent is not None else 0)

            spec = model.model_options.get("transformer_options", {}).get("promptrelay_spec")
            stride = int((spec or {}).get("temporal_stride", 8) or 8)
            overlap_lat = max(1, int(round(float(refine_overlap_frames) / stride)))
            segment_lengths = ((spec or {}).get("segment_lengths")
                               if refine_chunk_mode == "prompt groups" else None)
            chunks = plan_chunks(video_total, segment_lengths, overlap_lat, fallback_core=32)
            do_chunks = bool(chunked_refinement) and len(chunks) > 1

            if not do_chunks:
                guider = cls._run("CFGGuider", model=model, positive=positive,
                                  negative=negative, cfg=float(cfg))[0]
                sampled = cls._run("SamplerCustomAdvanced", noise=_FixedNoise(full_noise),
                                   guider=guider, sampler=sampler, sigmas=sig,
                                   latent_image=full_av)[0]
                if audio_latent is not None:
                    vid_lat, aud_lat = cls._run(
                        "LTXVSeparateAVLatent", av_latent=sampled)[:2]
                else:
                    vid_lat, aud_lat = sampled, None
                del guider, sampled
            else:
                log.info("[LTX Station Upscale] chunked refinement: %d chunks, "
                         "%d latent-frame overlap (%d pixel frames)",
                         len(chunks), overlap_lat, overlap_lat * stride)
                if getattr(full_noise, "is_nested", False):
                    noise_video, noise_audio = full_noise.unbind()
                else:
                    noise_video, noise_audio = full_noise, None
                video_cores, audio_cores = [], []
                for chunk in chunks:
                    cls._progress(node_id, "sample",
                                  f"Refining chunk {chunk.index + 1}/{len(chunks)}",
                                  chunk.index + 1, len(chunks))
                    log.info("[LTX Station Upscale] refine chunk %d/%d: core [%d:%d], "
                             "window [%d:%d] latent frames", chunk.index + 1,
                             len(chunks), chunk.core_start, chunk.core_end,
                             chunk.window_start, chunk.window_end)

                    v_chunk = _latent_slice(up, chunk.window_start, chunk.window_end)
                    nv = slice_tensor_time(noise_video, chunk.window_start, chunk.window_end)
                    a_chunk = None
                    na = None
                    if audio_latent is not None:
                        aw0, aw1 = proportional_bounds(
                            chunk.window_start, chunk.window_end, video_total, audio_total)
                        a_chunk = _latent_slice(audio_latent, aw0, aw1)
                        na = slice_tensor_time(noise_audio, aw0, aw1)
                        av_chunk = cls._run("LTXVConcatAVLatent",
                                            video_latent=v_chunk,
                                            audio_latent=a_chunk)[0]
                        chunk_noise = comfy.nested_tensor.NestedTensor((nv, na))
                    else:
                        aw0 = aw1 = 0
                        av_chunk = v_chunk
                        chunk_noise = nv

                    chunk_model = model.clone()
                    if spec:
                        q = shifted_promptrelay_segments(spec, chunk.window_start)
                        tpf = int(v_chunk["samples"].shape[3] * v_chunk["samples"].shape[4])
                        chunk_mask = create_mask_fn(
                            q, tpf, chunk.window_end - chunk.window_start)
                        chunk_model.model_options.setdefault(
                            "transformer_options", {})["promptrelay_mask_fn"] = chunk_mask
                    guider = cls._run("CFGGuider", model=chunk_model,
                                      positive=positive, negative=negative,
                                      cfg=float(cfg))[0]
                    sampled = cls._run(
                        "SamplerCustomAdvanced", noise=_FixedNoise(chunk_noise),
                        guider=guider, sampler=sampler, sigmas=sig,
                        latent_image=av_chunk)[0]
                    if audio_latent is not None:
                        cv, ca = cls._run("LTXVSeparateAVLatent", av_latent=sampled)[:2]
                    else:
                        cv, ca = sampled, None

                    c0, c1 = chunk.core_in_window
                    video_cores.append(_latent_slice(cv, c0, c1))
                    if ca is not None:
                        ac0_global, ac1_global = proportional_bounds(
                            chunk.core_start, chunk.core_end, video_total, audio_total)
                        ac0 = max(0, ac0_global - aw0)
                        ac1 = max(ac0, ac1_global - aw0)
                        if ac1 > ac0:
                            audio_cores.append(_latent_slice(ca, ac0, ac1))
                    del v_chunk, a_chunk, av_chunk, chunk_noise, chunk_model
                    del guider, sampled, cv, ca
                    _stage_cleanup(f"after refine chunk {chunk.index + 1}",
                                   bool(unload_between_stages), unload_models=False)

                vid_lat = _latent_from_cores(video_cores)
                aud_lat = _latent_from_cores(audio_cores)
                if int(vid_lat["samples"].shape[2]) != video_total:
                    raise RuntimeError("chunked refinement assembled the wrong video length")
                del video_cores, audio_cores

            # These objects are refinement-only and otherwise keep tensor
            # references alive through the much larger VAE decode.
            del sampler, sig, noise_factory, full_noise, full_av, up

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
            streamed_video_path = None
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
                    if stream_rtx_video:
                        # Encode each bounded RTX result immediately. The uint8
                        # conversion belongs at the encoder boundary; returning
                        # uint8 through IMAGE would make Create Video apply the
                        # 0..1 conversion a second time and corrupt the colors.
                        import av
                        import folder_paths

                        temp_dir = folder_paths.get_temp_directory()
                        os.makedirs(temp_dir, exist_ok=True)
                        token = uuid.uuid4().hex
                        silent_path = os.path.join(temp_dir, f"ltx_rtx_{token}_silent.mp4")
                        streamed_video_path = os.path.join(temp_dir, f"ltx_rtx_{token}.mp4")
                        container = None
                        stream = None
                        selected_variant = None
                        try:
                            container = av.open(silent_path, mode="w")
                            total_frames = int(images.shape[0])
                            batch_size = max(2, int(rtx_batch_size))
                            for batch_start in range(0, total_frames, batch_size):
                                batch = images[batch_start:batch_start + batch_size]
                                batch_last = None
                                choices = ((selected_variant,) if selected_variant else variants)
                                for variant in choices:
                                    label, kw = variant
                                    try:
                                        out = cls._run("RTXVideoSuperResolution",
                                                       images=batch, **kw)[0]
                                        selected_variant = variant
                                        batch_last = None
                                        break
                                    except TypeError as exc:
                                        batch_last = exc
                                    except Exception as exc:
                                        batch_last = exc
                                        break
                                if batch_last is not None:
                                    raise batch_last

                                out_cpu = out.detach().clamp(0, 1).to("cpu")
                                if stream is None:
                                    height, width = int(out_cpu.shape[1]), int(out_cpu.shape[2])
                                    stream = container.add_stream(
                                        "libx264",
                                        rate=Fraction(str(float(frame_rate or 24.0))))
                                    stream.width = width
                                    stream.height = height
                                    stream.pix_fmt = "yuv420p"
                                    stream.options = {"crf": "18", "preset": "medium"}
                                for frame_tensor in out_cpu:
                                    rgb = (frame_tensor * 255.0 + 0.5).to(
                                        __import__("torch").uint8).numpy()
                                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                                    for packet in stream.encode(frame):
                                        container.mux(packet)
                                del out, out_cpu
                                _cleanup_vram(unload_models=False)
                                log.info("[LTX Station Upscale] RTX batch %d-%d streamed",
                                         batch_start,
                                         min(total_frames - 1, batch_start + batch_size - 1))
                            if stream is None:
                                raise RuntimeError("RTX produced no frames")
                            for packet in stream.encode():
                                container.mux(packet)
                            container.close()
                            container = None
                            # Audio is muxed after its decoder runs below.
                            streamed_video_path = (silent_path, streamed_video_path)
                        except Exception as exc:
                            last = exc
                            if container is not None:
                                container.close()
                            for path in (silent_path, streamed_video_path):
                                if isinstance(path, str) and os.path.exists(path):
                                    try:
                                        os.remove(path)
                                    except OSError:
                                        pass
                            streamed_video_path = None
                    else:
                        # Compatibility path for short videos only. This returns
                        # a complete 4K IMAGE tensor and can consume substantial RAM.
                        for label, kw in variants:
                            try:
                                images = cls._run("RTXVideoSuperResolution",
                                                  images=images, **kw)[0]
                                last = None
                                break
                            except TypeError as exc:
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

            # Finalize the streamed RTX video and mux decoded audio without
            # re-encoding the already-compressed H.264 picture stream.
            video = None
            if isinstance(streamed_video_path, tuple):
                silent_path, final_path = streamed_video_path
                muxed = False
                wav_path = None
                if audio is not None:
                    try:
                        import numpy as np
                        from imageio_ffmpeg import get_ffmpeg_exe

                        waveform = audio["waveform"].detach().to("cpu")
                        while waveform.ndim > 2:
                            waveform = waveform[0]
                        if waveform.ndim == 1:
                            waveform = waveform.unsqueeze(0)
                        pcm = (waveform.clamp(-1, 1).transpose(0, 1).numpy()
                               * 32767.0).astype(np.int16)
                        wav_path = os.path.splitext(final_path)[0] + ".wav"
                        with wave.open(wav_path, "wb") as wav:
                            wav.setnchannels(int(pcm.shape[1]))
                            wav.setsampwidth(2)
                            wav.setframerate(int(audio.get("sample_rate", 48000)))
                            wav.writeframes(pcm.tobytes())
                        result = subprocess.run([
                            get_ffmpeg_exe(), "-y", "-loglevel", "error",
                            "-i", silent_path, "-i", wav_path,
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                            "-shortest", final_path,
                        ], capture_output=True, text=True, check=False)
                        if result.returncode != 0:
                            raise RuntimeError(result.stderr.strip() or "ffmpeg mux failed")
                        muxed = True
                    except Exception as exc:
                        log.warning("[LTX Station Upscale] audio mux failed; returning "
                                    "silent RTX video: %s", exc)
                    finally:
                        if wav_path and os.path.exists(wav_path):
                            try:
                                os.remove(wav_path)
                            except OSError:
                                pass
                if muxed:
                    try:
                        os.remove(silent_path)
                    except OSError:
                        pass
                else:
                    os.replace(silent_path, final_path)
                video = InputImpl.VideoFromFile(final_path)

            try:
                frame_count = int(images.shape[0])
                h, w = int(images.shape[1]), int(images.shape[2])
                log.info("[LTX Station Upscale] finished: %d frame(s) at %dx%d",
                         frame_count, w, h)
            except Exception:
                frame_count = 0

            cls._progress(node_id, "finish", "Done", 4, 4)
            return io.NodeOutput(
                images, audio, float(frame_rate or 24.0), frame_count, video)

    return LTXDirectorStationUpscale
