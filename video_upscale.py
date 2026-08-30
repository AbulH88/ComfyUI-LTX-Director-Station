"""
LTX Station Video Upscale (4K, from images) - take ANY video to 4K.

The sibling node, LTXDirectorStationUpscale, starts from a latent and so only
works with our own director. This one starts from IMAGES, which means it can be
wired to anything that produces frames: the MiniMax H3 Director, a video loader,
another model's output.

The bridge is the one proven in the MINIMAX_H3_LTX2.5_Upscaler workflow:

    images ---> VAEEncode (LTX video VAE) --------> LATENT
    prompt ---> CLIPTextEncode x2 -> LTXVConditioning
    audio  ---> LTXVAudioVAEEncode ---------------> audio LATENT
                          |
                          v
             (everything from here on is LTXDirectorStationUpscale,
              called directly so there is exactly one copy of the
              upsample / refine / tiled-decode / RTX chain)

Why the prompt is re-encoded rather than reused: a foreign model's conditioning
is meaningless to LTX. The H3 director does not even expose one - it outputs
images and audio only. So the refine pass gets fresh LTX conditioning built from
a short text description of the clip.

Cost of the bridge: pixels are decoded by one model and re-encoded by another,
which loses a little detail compared with staying in latent space. That is
inherent to crossing models, and it is the same trade the reference workflow
makes. When the source IS our own director, use LTXDirectorStationUpscale
instead and skip the round trip.
"""

import logging

import comfy.samplers
from comfy_api.latest import io

from .aio import _cleanup_vram

log = logging.getLogger(__name__)

DEFAULT_NEGATIVE = "worst quality, blurry, jittery, distorted"


def build_video_upscale(upscale_cls):
    """`upscale_cls` is the class returned by build_upscale(); we delegate to it."""

    class LTXStationVideoUpscale(io.ComfyNode):

        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="LTXStationVideoUpscale",
                display_name="LTX Station Video Upscale (4K, from images)",
                category="LTX Director Station",
                description=(
                    "Takes any video frames to 4K with the LTX 2.5 latent upscaler: "
                    "encode -> latent x2 -> short refine -> tiled decode -> RTX Video "
                    "Super Resolution. Wire the 'images' (and 'audio') output of the "
                    "MiniMax H3 Director, a video loader, or any other source. If the "
                    "source is our own LTX director, prefer 'LTX Director Station "
                    "Upscale (4K)' - it skips the pixel round trip."
                ),
                inputs=[
                    io.Image.Input(
                        "images",
                        tooltip="Frames to upscale, e.g. the H3 Director's 'images' output.",
                    ),
                    io.Model.Input(
                        "model",
                        tooltip="LTX 2.5 transformer - NOT the H3 model. The refine pass "
                                "runs in LTX latent space.",
                    ),
                    io.Clip.Input("clip", tooltip="LTX 2.5 text encoder (Gemma4)."),
                    io.Vae.Input(
                        "vae", display_name="video_vae",
                        tooltip="LTX 2.5 video VAE. Encodes the incoming frames AND "
                                "decodes the result.",
                    ),
                    io.Custom("LATENT_UPSCALE_MODEL").Input(
                        "upscale_model",
                        tooltip="ltx-2.5-latent-spatial-upscaler-x2-*",
                    ),

                    io.Audio.Input(
                        "audio", optional=True,
                        tooltip="Optional. Carried through the refine pass so it stays "
                                "in sync with the video.",
                    ),
                    io.Vae.Input(
                        "audio_vae", optional=True, display_name="audio_vae",
                        tooltip="LTX 2.5 audio VAE. Required if 'audio' is connected.",
                    ),
                    io.Float.Input(
                        "frame_rate", default=24.0, min=1.0, max=240.0, optional=True,
                        tooltip="Connect the source's fps output.",
                    ),

                    io.String.Input(
                        "prompt", multiline=True, default="", optional=True,
                        tooltip="Short description of the clip. The refine pass needs LTX "
                                "conditioning and a foreign model's conditioning cannot be "
                                "reused, so describe the shot here. Empty = unguided polish.",
                    ),
                    io.String.Input(
                        "negative_prompt", multiline=True,
                        default=DEFAULT_NEGATIVE, optional=True,
                    ),

                    io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF,
                                 control_after_generate=True),
                    io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1),
                    io.Combo.Input("sampler_name",
                                   options=comfy.samplers.KSampler.SAMPLERS,
                                   default="euler_ancestral"),
                    io.String.Input(
                        "sigmas", default="0.85, 0.7250, 0.4219, 0.0",
                        tooltip="Refine schedule. Lower the first value for a gentler pass "
                                "that stays closer to the source.",
                    ),

                    io.Boolean.Input("rtx_super_resolution", default=True, optional=True),
                    io.Combo.Input("rtx_quality",
                                   options=["ULTRA", "HIGH", "MEDIUM", "LOW"],
                                   default="ULTRA", optional=True),
                    io.Float.Input("rtx_multiplier", default=2.0, min=1.0, max=4.0,
                                   step=0.5, optional=True),
                ],
                outputs=[
                    io.Image.Output(display_name="images"),
                    io.Audio.Output(display_name="audio"),
                    io.Float.Output(display_name="frame_rate"),
                    io.Int.Output(display_name="frame_count"),
                ],
                hidden=[io.Hidden.unique_id],
            )

        @classmethod
        def execute(cls, images, model, clip, vae, upscale_model,
                    audio=None, audio_vae=None, frame_rate=24.0,
                    prompt="", negative_prompt=DEFAULT_NEGATIVE,
                    seed=42, cfg=1.0, sampler_name="euler_ancestral",
                    sigmas="0.85, 0.7250, 0.4219, 0.0",
                    rtx_super_resolution=True, rtx_quality="ULTRA", rtx_multiplier=2.0,
                    **_ignored) -> io.NodeOutput:

            run = upscale_cls._run  # same node runner, same error handling

            try:
                log.info("[LTX Station VideoUpscale] source: %d frame(s) at %dx%d",
                         int(images.shape[0]), int(images.shape[2]), int(images.shape[1]))
            except Exception:
                pass

            # 1. Frames -> LTX latent space.
            log.info("[LTX Station VideoUpscale] Encoding frames to latent (0/2)")
            _cleanup_vram(unload_models=False)
            latent = run("VAEEncode", pixels=images, vae=vae)[0]

            # 2. Fresh LTX conditioning. The source model's conditioning (if it
            #    exposes one at all) means nothing to this transformer.
            pos = run("CLIPTextEncode", text=str(prompt or ""), clip=clip)[0]
            neg = run("CLIPTextEncode", text=str(negative_prompt or ""), clip=clip)[0]
            pos, neg = run("LTXVConditioning", positive=pos, negative=neg,
                           frame_rate=float(frame_rate or 24.0))[:2]

            # 3. Audio, if the source carried any.
            audio_latent = None
            if audio is not None and audio_vae is not None:
                try:
                    audio_latent = run("LTXVAudioVAEEncode",
                                       audio=audio, audio_vae=audio_vae)[0]
                except Exception as exc:
                    log.warning("[LTX Station VideoUpscale] audio encode failed (%s) - "
                                "continuing without audio.", exc)
            elif audio is not None and audio_vae is None:
                log.warning("[LTX Station VideoUpscale] 'audio' is connected but "
                            "'audio_vae' is not - audio will be dropped.")

            # 4. Hand off to the tested upscale chain. Delegating rather than
            #    re-implementing keeps the upsample / refine / decode ladder /
            #    RTX handling in exactly one place.
            log.info("[LTX Station VideoUpscale] Handing off to the 4K chain (1/2)")
            return upscale_cls.execute(
                model=model, video_latent=latent, positive=pos, negative=neg,
                vae=vae, upscale_model=upscale_model,
                audio_latent=audio_latent, audio_vae=audio_vae,
                frame_rate=float(frame_rate or 24.0),
                seed=seed, cfg=cfg, sampler_name=sampler_name, sigmas=sigmas,
                rtx_super_resolution=rtx_super_resolution,
                rtx_quality=rtx_quality, rtx_multiplier=rtx_multiplier,
            )

    LTXStationVideoUpscale.__name__ = "LTXStationVideoUpscale"
    LTXStationVideoUpscale.__qualname__ = "LTXStationVideoUpscale"
    return LTXStationVideoUpscale
