"""
LTX Director Station — All-in-One node.

Runs the whole LTX 2.5 director pipeline inside a single node, the way the
MiniMax H3 Director does: timeline/prompt groups in, finished frames + audio out.

Internally it orchestrates exactly the same chain the reference workflow wires by
hand, calling the stock ComfyUI node classes so behaviour matches the graph
version 1:1:

    LTXDirector                -> conditioning, latents, guide data
    LTXVConditioning           -> frame-rate conditioning
    LTX Director Guide         -> apply guides/keyframes
    LTXVConcatAVLatent         -> join video+audio latents
    CFGGuider / KSamplerSelect / BasicScheduler / RandomNoise
    SamplerCustomAdvanced      -> stage 1 sampling
    LTXVSeparateAVLatent
    LTX Director Crop Guides   -> strip guide frames
    VAEDecode / LTXVAudioVAEDecode -> IMAGE + AUDIO
"""

import logging

import comfy.samplers
from comfy_api.latest import io

log = logging.getLogger(__name__)


# Final delivery size -> the long edge we actually render at.
# The 4K chain multiplies by 4 (x2 latent upscale, then x2 RTX super resolution),
# so render long edge = final long edge / 4. 960 reproduces the LTX 2.5 Master
# workflow exactly: 1920x1088 target, halved to 960x544 to render, x2, then x2.
OUTPUT_PRESETS = {
    "4K  (render 960 - matches the Master workflow)": 960,
    "3.5K  (render 864)": 864,
    "2.8K  (render 704 - lightest)": 704,
    "5K  (render 1216 - heavy)": 1216,
    "Use the timeline UI's resolution": 0,
}


def _nodes():
    """Stock ComfyUI node classes, looked up lazily (they register after us)."""
    from nodes import NODE_CLASS_MAPPINGS as M
    return M


def _cleanup_vram(unload_models: bool = True) -> None:
    """Release GPU memory between phases.

    This is the sequence the MiniMax H3 Director uses between segments
    (director/vram_cleanup.py). The cleanup_models_gc() / cleanup_models() calls
    matter: unload_all_models() alone leaves ComfyUI's model bookkeeping holding
    references, so the transformer's weights are not actually freed.
    """
    import gc

    gc.collect()
    try:
        import comfy.model_management as mm

        mm.cleanup_models_gc()
        if unload_models:
            mm.unload_all_models()
            mm.cleanup_models()
        mm.soft_empty_cache()
    except Exception as exc:  # pragma: no cover
        log.warning("[LTX Station AIO] VRAM cleanup failed: %s", exc)


def _is_oom(exc: BaseException) -> bool:
    """True for CUDA/Torch out-of-memory style failures."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "outofmemory" in text or "cuda error" in text


def _tree_to_cpu(value):
    """Move completed preview media off CUDA without changing its container shape."""
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
    except Exception:
        return value
    if isinstance(value, dict):
        return {key: _tree_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_tree_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_tree_to_cpu(item) for item in value)
    return value


def build_aio(base_director, guide_cls, crop_cls, execute_node, unpack):
    """Create the All-in-One class.

    Parameters mirror what __init__ already has to hand so this module needs no
    knowledge of how the vendored package was imported.
    """

    class LTXDirectorStationAIO(base_director):  # type: ignore[misc, valid-type]

        @classmethod
        def define_schema(cls):
            schema = super().define_schema()
            schema.node_id = "LTXDirectorStationAIO"
            schema.display_name = "LTX Director Station (All-in-One)"
            schema.category = "LTX Director Station"
            schema.description = (
                "The whole LTX 2.5 director pipeline in one node: prompt groups in, "
                "finished frames and audio out. Sampling, guides and "
                "decoding all run internally: no sampler / guide / VAE-decode wiring needed. "
                "Upscaling is deliberately left out - do it downstream with the upscaler of your choice."
            )

            extra = [
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                    tooltip="Sampling seed.",
                ),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1,
                               tooltip="Classifier-free guidance scale."),
                io.Int.Input("steps", default=12, min=1, max=1000,
                             tooltip="Stage 1 sampling steps."),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS,
                               default="euler_ancestral"),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS,
                               default="linear_quadratic"),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),

                # --- Widgets the vendored H3 interface reads/writes -------------
                # Its editor looks up exactly these names. They are the UI's
                # storage; execute() translates them into the LTX inputs below.
                io.Combo.Input(
                    "task_type",
                    options=["i2v — Image to Video", "t2v — Text to Video"],
                    default="i2v — Image to Video",
                    tooltip="Used by the timeline UI. LTX decides i2v vs t2v from whether "
                            "a prompt group has an image, so this is presentational.",
                ),
                io.String.Input("global_prompt", multiline=True, default="", optional=True,
                                tooltip="Conditions the whole video."),
                io.Int.Input("total_frames", default=120, min=1, max=100000,
                             tooltip="Total frame count, maintained by the timeline UI."),
                io.Int.Input("width", default=1344, min=0, max=16384, step=32),
                io.Int.Input("height", default=736, min=0, max=16384, step=32),
                io.Int.Input("ref_max_size", default=1024, min=0, max=16384, step=32,
                             tooltip="Longest edge for reference images (timeline UI)."),

                # Keep LAST and optional - see note above about widget ordering.
                io.Combo.Input(
                    "output_size", options=list(OUTPUT_PRESETS.keys()),
                    default="4K  (render 960 - matches the Master workflow)",
                    optional=True,
                    tooltip="Final delivery size. The node renders SMALL and the "
                            "'LTX Director Station Upscale (4K)' node doubles it in latent "
                            "space and again with RTX Super Resolution, so the render is a "
                            "quarter of the number shown. Aspect comes from the timeline "
                            "UI's Output resolution dropdown, so 16:9 / 9:16 / 1:1 all "
                            "work from the same setting.",
                ),
                io.Boolean.Input(
                    "low_vram", default=False, optional=True,
                    tooltip="Tile the VAE encode/decode to cut peak VRAM. Leave OFF for "
                            "best quality: tiled decode can show faint seams in flat areas "
                            "and slight flicker between temporal chunks. The node already "
                            "falls back to tiled decode automatically if a normal decode "
                            "runs out of memory, so only enable this if that fallback is "
                            "also failing.",
                ),
            ]
            try:
                schema.inputs = list(schema.inputs) + extra
            except Exception as exc:  # pragma: no cover
                log.warning("[LTX Station AIO] could not extend inputs: %s", exc)

            # De-duplicate ids, keeping the LATER definition (so the plain
            # global_prompt widget added above replaces the upstream
            # force_input socket) but at the EARLIER position.
            #
            # Position matters: ComfyUI serialises widget values positionally, so
            # moving a widget shifts every value after it onto the wrong widget
            # (that produced display_mode=18, i.e. img_compression's value).
            # optional_latent is dropped outright - the director builds its own.
            try:
                drop = {"optional_latent"}
                by_id, order = {}, []
                for i in schema.inputs:
                    iid = getattr(i, "id", None)
                    if iid in drop:
                        continue
                    if iid not in by_id:
                        order.append(iid)
                    by_id[iid] = i          # later definition wins, slot kept
                schema.inputs = [by_id[k] for k in order]
            except Exception as exc:  # pragma: no cover
                log.warning("[LTX Station AIO] could not prune inputs: %s", exc)

            # Upstream names the video VAE just "vae", which is easy to confuse
            # with "audio_vae" sitting right next to it. Relabel both (the ids -
            # and therefore the Python kwargs - are untouched).
            for inp in schema.inputs:
                iid = getattr(inp, "id", None)
                if iid == "vae":
                    inp.display_name = "video_vae"
                    inp.tooltip = ("Video VAE (e.g. ltx-2.5-video-vae-*). Required - "
                                   "used to encode guides and decode the final frames.")
                elif iid == "audio_vae":
                    inp.display_name = "audio_vae"
                    inp.tooltip = ("Audio VAE (e.g. ltx-2.5-audio-vae-*). Optional - "
                                   "connect it to get the 'audio' output.")

            # unique_id lets progress events address this node in the UI.
            try:
                schema.hidden = list(getattr(schema, "hidden", None) or []) + [io.Hidden.unique_id]
            except Exception as exc:  # pragma: no cover
                log.debug("[LTX Station AIO] could not request unique_id: %s", exc)

            # NOTE: append only. Existing graphs link to slots 0-3 by index, so
            # inserting anywhere else would silently rewire them.
            schema.outputs = [
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.Float.Output(display_name="frame_rate"),
                io.Int.Output(display_name="frame_count"),
                # --- feed for "LTX Director Station Upscale (4K)" -------------
                # The 4K path re-samples in latent space, so it needs the latent
                # and the conditioning that produced it - not just the frames.
                io.Latent.Output(display_name="video_latent"),
                io.Latent.Output(display_name="audio_latent"),
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Model.Output(display_name="model"),
            ]
            return schema

        # -- run status -----------------------------------------------------
        @staticmethod
        def _progress(node_id, phase, label, value, total):
            """Drive the interface's 'Run status' bar.

            Payload shape matches what the vendored editor's setRunProgress()
            expects (see minimax_timeline.js).
            """
            if not node_id:
                return
            payload = {
                "node_id": str(node_id),
                "segment": 1,
                "segment_total": 1,
                "timeline_segment": 1,
                "timeline_segment_total": 1,
                "partial_run": False,
                "phase": phase,
                "phase_label": label,
                "phase_value": value,
                "phase_max": total,
                "overall_value": value,
                "overall_max": total,
                "remaining_segments": 0,
            }
            try:
                from server import PromptServer
                srv = PromptServer.instance
                if srv:
                    srv.send_sync("minimax_director_progress", payload, srv.client_id)
            except Exception as exc:  # pragma: no cover
                log.debug("[LTX Station AIO] progress send skipped: %s", exc)
            log.info("[LTX Station AIO] %s (%s/%s)", label, value, total)

        # -- helpers -------------------------------------------------------
        @staticmethod
        def _exec(node_class, **kw):
            """Invoke a node's entrypoint, whether `execute` is a classmethod or
            a plain instance method.

            The vendored `_execute_comfy_node` calls `node_class.execute(**kw)`
            unconditionally, which raises "missing 1 required positional
            argument: 'self'" for nodes that define `execute` as an instance
            method (LTXDirectorCropGuides is one).
            """
            import inspect

            fn = getattr(node_class, "execute", None)
            if fn is not None:
                # A classmethod fetched from the class is already bound;
                # an instance method comes back as a plain function.
                if inspect.ismethod(fn):
                    return fn(**kw)
                return node_class().execute(**kw)
            return execute_node(node_class, **kw)

        @classmethod
        def _run(cls, node_id, **kw):
            M = _nodes()
            node_cls = M.get(node_id)
            if node_cls is None:
                raise RuntimeError(f"[LTX Station AIO] required node '{node_id}' is not available")
            return unpack(cls._exec(node_cls, **kw))

        @staticmethod
        def _parse_sigmas(text):
            import torch
            vals = []
            for part in str(text or "").replace(";", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                try:
                    vals.append(float(part))
                except ValueError:
                    continue
            if len(vals) < 2:
                return None
            return torch.tensor(vals, dtype=torch.float32)

        # -- H3 UI -> LTX translation --------------------------------------
        @staticmethod
        def _translate_h3_timeline(kw):
            """Convert what the vendored H3 editor stores into LTX's inputs.

            The editor writes `timeline_data` shaped like:
                { totalFrames, frameRate,
                  segments: [{ start, length, prompt, genImage: {imageFile} }],
                  output: { width, height, ... } }

            The LTX director instead reads `local_prompts` ("a | b | c"),
            `segment_lengths` ("124,124"), `guide_strength` (one entry per IMAGE
            segment, in start order) and `timeline_data.segments` shaped as
            {type:"image", imageFile, start, length}.
            """
            import json as _json

            raw = kw.get("timeline_data") or ""
            try:
                td = _json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:
                td = {}
            segs = td.get("segments") or []
            if not isinstance(segs, list) or not segs:
                return  # nothing from the UI yet; leave the node's own values

            segs = sorted(segs, key=lambda s: int(s.get("start", 0) or 0))

            fps = float(td.get("frameRate") or kw.get("frame_rate") or 24) or 24.0
            prompts, lengths, guides, image_segs = [], [], [], []
            cursor = 0
            for s in segs:
                length = int(s.get("length") or s.get("frameCount") or 0)
                if length <= 0:
                    length = max(1, int(round(float(s.get("durationSec") or 5) * fps)))
                prompts.append(str(s.get("prompt") or ""))
                lengths.append(length)

                img = (s.get("genImage") or {}).get("imageFile") or ""
                if img:
                    image_segs.append({
                        "id": str(s.get("id") or f"h3img{len(image_segs)}"),
                        "type": "image",
                        "imageFile": img,
                        "start": cursor,
                        "length": 1,
                    })
                    guides.append("%.2f" % float(s.get("guideStrength", 1.0) or 1.0))
                cursor += length

            total = sum(lengths)
            kw["local_prompts"] = " | ".join(prompts)
            kw["segment_lengths"] = ",".join(str(l) for l in lengths)
            kw["guide_strength"] = ",".join(guides)

            # Render window, both views kept consistent.
            kw["start_frame"] = 0
            kw["end_frame"] = total
            kw["duration_frames"] = total
            kw["start_second"] = 0.0
            kw["end_second"] = round(total / fps, 3)
            kw["duration_seconds"] = round(total / fps, 3)
            kw["frame_rate"] = fps

            out = td.get("output") or {}
            w = int(out.get("width") or kw.get("width") or 0)
            h = int(out.get("height") or kw.get("height") or 0)
            if w > 0:
                kw["custom_width"] = w
            if h > 0:
                kw["custom_height"] = h

            gp = td.get("global_prompt")
            if gp is None:
                gp = (td.get("global") or {}).get("prompt")
            if gp:
                kw["global_prompt"] = gp

            # Hand the LTX director a timeline_data it understands: image guides
            # only, plus the global prompt it looks for.
            kw["timeline_data"] = _json.dumps({
                "segments": image_segs,
                "global_prompt": kw.get("global_prompt") or "",
                "mainTrackEnabled": True,
                "audioTrackEnabled": True,
                "motionTrackEnabled": True,
            })

        # -- main ----------------------------------------------------------
        @classmethod
        def execute(cls, **kw):
            # Pull out our own controls; everything else belongs to the director.
            seed = kw.pop("seed", 0)
            cfg = kw.pop("cfg", 1.0)
            steps = kw.pop("steps", 12)
            sampler_name = kw.pop("sampler_name", "euler_ancestral")
            scheduler = kw.pop("scheduler", "linear_quadratic")
            denoise = kw.pop("denoise", 1.0)
            low_vram = bool(kw.pop("low_vram", False))

            # Fold the H3 editor's state into the LTX inputs, then drop the
            # widgets that exist purely for that UI.
            try:
                cls._translate_h3_timeline(kw)
            except Exception as exc:
                log.warning("[LTX Station AIO] timeline translation failed (%s); "
                            "falling back to the raw widget values.", exc)
            # Clamp the render size. The timeline UI still picks the ASPECT; this
            # just caps how big we actually sample, because the 4K path upscales
            # afterwards rather than generating large.
            base_long_edge = OUTPUT_PRESETS.get(
                kw.pop("output_size", None), 960)
            if base_long_edge > 0:
                w = int(kw.get("custom_width") or 0)
                h = int(kw.get("custom_height") or 0)
                # Scale TO the target, up or down. Only clamping downward made
                # the preset a no-op whenever the timeline UI happened to be set
                # smaller than the target, so "4K" silently produced 3.5K.
                if w > 0 and h > 0 and max(w, h) != base_long_edge:
                    scale = base_long_edge / float(max(w, h))
                    snap = lambda v: max(32, int(round(v * scale / 32.0)) * 32)
                    nw, nh = snap(w), snap(h)
                    log.info("[LTX Station AIO] base_long_edge=%d: rendering %dx%d "
                             "instead of %dx%d (upscale node takes it from here).",
                             base_long_edge, nw, nh, w, h)
                    kw["custom_width"], kw["custom_height"] = nw, nh

            for ui_only in ("task_type", "total_frames", "width", "height", "ref_max_size"):
                kw.pop(ui_only, None)

            vae = kw.get("vae")
            audio_vae = kw.get("audio_vae")

            try:
                node_id = getattr(getattr(cls, "hidden", None), "unique_id", None)
            except Exception:
                node_id = None

            cls._progress(node_id, "encode", "Encoding prompts and guides", 0, 4)

            # 1. Director — unmodified upstream behaviour.
            out = unpack(super().execute(**kw))
            (model, positive, negative, video_latent, audio_latent,
             guide_data, motion_guide_data, frame_rate, combined_audio) = (list(out) + [None] * 9)[:9]

            if vae is None:
                raise RuntimeError("[LTX Station AIO] a video 'vae' must be connected.")

            # 2. Frame-rate conditioning.
            positive, negative = cls._run(
                "LTXVConditioning", positive=positive, negative=negative,
                frame_rate=float(frame_rate or 24.0),
            )[:2]

            def guided(pos, neg, latent, mdl):
                res = unpack(cls._exec(
                    guide_cls, positive=pos, negative=neg, vae=vae, latent=latent,
                    guide_data=guide_data, motion_guide_data=motion_guide_data, model=mdl,
                    # LTX's own tiled-encode path (ltx_director_guide.py)
                    use_tiled_encode=low_vram, tile_size=256, tile_overlap=64,
                ))
                # positive, negative, latent, model, latent_downscale_factor
                return (list(res) + [None] * 5)[:5]

            def sample(mdl, pos, neg, vid_lat, aud_lat, sigmas=None, n_steps=steps):
                av = cls._run("LTXVConcatAVLatent", video_latent=vid_lat, audio_latent=aud_lat)[0]
                guider = cls._run("CFGGuider", model=mdl, positive=pos, negative=neg, cfg=float(cfg))[0]
                sampler = cls._run("KSamplerSelect", sampler_name=sampler_name)[0]
                if sigmas is None:
                    sigmas = cls._run(
                        "BasicScheduler", model=mdl, scheduler=scheduler,
                        steps=int(n_steps), denoise=float(denoise),
                    )[0]
                noise = cls._run("RandomNoise", noise_seed=int(seed))[0]
                sampled = cls._run(
                    "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                    sigmas=sigmas, latent_image=av,
                )[0]
                return cls._run("LTXVSeparateAVLatent", av_latent=sampled)[:2]

            # 3. Stage 1. The text encoder (~14 GB) has done its job by now;
            # release it before the transformer is loaded for sampling.
            _cleanup_vram(unload_models=False)
            cls._progress(node_id, "guide", "Applying guides", 1, 4)
            pos1, neg1, lat1, model1, _ = guided(positive, negative, video_latent, model)
            cls._progress(node_id, "sample", "Sampling", 2, 4)
            vid_lat, aud_lat = sample(model1, pos1, neg1, lat1, audio_latent)

            # 4. Strip the guide frames back off, then decode.
            #
            # Crop does two things that matter to whatever runs after this node:
            # it trims the appended keyframe frames off the latent, AND it
            # clears keyframe_idxs from the conditioning. Both are required
            # before the latent can be spatially upscaled -- keyframe_idxs
            # records token positions against the ORIGINAL resolution, so after
            # a 2x upsample the model rejects it outright:
            #
            #   ValueError: keyframe_idxs holds 960 tokens, which is not a whole
            #   number of 1920-token latent frames.
            #
            # So the cropped latent/conditioning are what we hand downstream,
            # not the raw sampler output.
            crop_pos, crop_neg, final_lat = (list(unpack(cls._exec(
                crop_cls, positive=pos1, negative=neg1, latent=vid_lat,
            ))) + [None] * 3)[:3]
            if final_lat is None:
                final_lat = vid_lat
            if crop_pos is None:
                crop_pos = pos1
            if crop_neg is None:
                crop_neg = neg1

            cls._progress(node_id, "decode", "Decoding frames", 3, 4)

            # The whole pipeline runs inside ONE node, so ComfyUI never gets the
            # chance it would in a wired graph to unload the transformer before
            # VAEDecode. Decoding a full-length video latent on top of a resident
            # ~20 GB transformer is what pushed a 32 GB card to 27 GB allocated /
            # 35 GB reserved and hard-OOM'd. Drop the sampling models first.
            _cleanup_vram(unload_models=True)

            # Decoding is where Full HD blows up: a 1920x1088 x N-frame latent
            # will not decode in one shot on a 32 GB card. Escalate in the order
            # that costs the least quality:
            #
            #   1. plain decode                      - best quality
            #   2. temporal chunking only            - no spatial seams at all,
            #      because tile_size is set larger than the frame, so there is a
            #      single spatial tile. Memory for video decode is dominated by
            #      frames-at-once, so this is where the win comes from.
            #   3. spatial + temporal tiling         - last resort, can show
            #      faint seams in flat areas.
            #
            # temporal_overlap stays at ComfyUI's default 8; shrinking it saves a
            # little more memory but is what causes flicker between chunks.
            def _decode_master(temporal=128):
                # Settings proven in jimi's "LTX 2.5 Master" 4K workflow, which
                # decodes ~1408x1024 with these exact numbers.
                return cls._run(
                    "VAEDecodeTiled", samples=final_lat, vae=vae,
                    tile_size=992, overlap=64,
                    temporal_size=temporal, temporal_overlap=32,
                )[0]

            def _decode_temporal(temporal=16):
                # No spatial split (tile larger than any frame) - avoids seams
                # entirely, saves memory purely by decoding fewer frames at once.
                return cls._run(
                    "VAEDecodeTiled", samples=final_lat, vae=vae,
                    tile_size=4096, overlap=64,
                    temporal_size=temporal, temporal_overlap=8,
                )[0]

            def _try(fn, label):
                try:
                    log.info("[LTX Station AIO] decode: %s", label)
                    return fn(), None
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    log.warning("[LTX Station AIO] decode (%s) ran out of memory.", label)
                    _cleanup_vram(unload_models=True)
                    return None, exc

            images, err = None, None
            ladder = (
                [("temporal chunks of 32, tiled 992 (low_vram)", lambda: _decode_master(32)),
                 ("temporal chunks of 16, tiled 992", lambda: _decode_master(16))]
                if low_vram else
                [("full frame, single pass",
                  lambda: cls._run("VAEDecode", samples=final_lat, vae=vae)[0]),
                 ("tiled 992 / temporal 128 (Master workflow settings)", _decode_master),
                 ("temporal chunks of 32, tiled 992", lambda: _decode_master(32)),
                 ("temporal chunks of 16, no spatial split", lambda: _decode_temporal(16)),
                 ("temporal chunks of 8, no spatial split", lambda: _decode_temporal(8))]
            )
            for label, fn in ladder:
                images, err = _try(fn, label)
                if images is not None:
                    break
            if images is None:
                raise err

            audio = combined_audio
            if audio_vae is not None and aud_lat is not None:
                _cleanup_vram(unload_models=False)
                try:
                    audio = cls._run("LTXVAudioVAEDecode", samples=aud_lat, audio_vae=audio_vae)[0]
                except Exception as exc:
                    log.warning("[LTX Station AIO] audio decode failed (%s); "
                                "falling back to the director's combined_audio.", exc)

            try:
                frame_count = int(images.shape[0])
            except Exception:
                frame_count = 0

            # The downstream 4K node consumes final_lat, not these decoded
            # previews. Keeping an 80-second IMAGE batch on CUDA can pin many
            # gigabytes while the 20 GB refinement model is staged.
            images = _tree_to_cpu(images)
            audio = _tree_to_cpu(audio)
            _cleanup_vram(unload_models=False)

            cls._progress(node_id, "finish", "Done", 4, 4)
            log.info("[LTX Station AIO] finished: %d frame(s) at %.2f fps",
                     frame_count, float(frame_rate or 24.0))
            return io.NodeOutput(
                images, audio, float(frame_rate or 24.0), frame_count,
                final_lat, aud_lat, crop_pos, crop_neg, model1,
            )

    LTXDirectorStationAIO.__name__ = "LTXDirectorStationAIO"
    LTXDirectorStationAIO.__qualname__ = "LTXDirectorStationAIO"
    return LTXDirectorStationAIO
