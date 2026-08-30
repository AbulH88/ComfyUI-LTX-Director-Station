"""
LTX Director Station
====================
A self-contained ComfyUI node pack: the LTX 2.5 Director pipeline with a
MiniMax-H3-Director style interface (stacked prompt-group cards).

This pack is STANDALONE. It vendors the upstream Python it needs under
./vendor, so it can be dropped into any ComfyUI install on its own — the
original LTX-2.5-Director pack does not need to be present.

Licensing / attribution
-----------------------
The vendored code in ./vendor is taken from:

    LTX-2.5-Director  —  https://github.com/CGlide/LTX-2.5-Director
    which is itself built on WhatDreamsCost's LTX Director
    https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI

Both are licensed GPL-3.0. This pack is therefore also GPL-3.0; the full
licence text ships as ./LICENSE.

Changes made to the vendored sources (as required by GPL-3.0 §5):
  * The vendored .py files are BYTE-IDENTICAL copies of upstream. No edits.
  * Instead, HTTP route registration is de-duplicated at import time by this
    file (see _dedup_routes below), so this pack can coexist with an installed
    copy of the original without aiohttp raising on duplicate route paths.
  * Node ids are given a "Station" suffix so both packs can be installed
    together without colliding.
  * A new node, LTXDirectorStationH3, subclasses the upstream LTXDirector and
    changes only its identity; the H3-style front-end lives in js/station.js.

Nodes registered
----------------
  LTXDirectorStationH3         LTX Director Station (H3 style)
  LTXDirectorGuideStation      LTX Director Guide (Station)
  LTXDirectorCropGuidesStation LTX Director Crop Guides (Station)
  CleanLatentSliceStation      Clean Latent Slice (Station)
  LTXChunkWriterStation        LTX Chunk Writer (Station)
  LTXChunkAssemblerStation     LTX Chunk Assembler (Station)
"""

import contextlib
import logging

log = logging.getLogger(__name__)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./js"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


class _DedupRoutes:
    """Proxy over aiohttp's RouteTableDef that silently drops duplicate paths.

    The vendored modules register their HTTP routes at import time. If the
    original LTX-2.5-Director pack is also installed, those same paths are
    already registered and aiohttp would raise. Rather than editing upstream
    source, we swap in this proxy for the duration of the import.
    """

    def __init__(self, real):
        self._real = real
        self._seen = set()
        # Learn what upstream (or a previous import) already registered.
        for item in getattr(real, "_items", []) or []:
            path = getattr(item, "path", None)
            method = getattr(item, "method", None)
            if path:
                self._seen.add((str(method).upper(), path))

    def _verb(self, method):
        def register(path, *args, **kwargs):
            key = (method.upper(), path)
            if key in self._seen:
                # Already served by another copy of this code — keep the
                # function, skip the registration.
                def passthrough(fn):
                    return fn

                return passthrough
            self._seen.add(key)
            return getattr(self._real, method)(path, *args, **kwargs)

        return register

    def __getattr__(self, name):
        if name in ("get", "post", "put", "delete", "patch", "head"):
            return self._verb(name)
        return getattr(self._real, name)


@contextlib.contextmanager
def _dedup_routes():
    """Temporarily install the de-duplicating route proxy."""
    try:
        from server import PromptServer
    except Exception:
        yield
        return

    inst = getattr(PromptServer, "instance", None)
    real = getattr(inst, "routes", None) if inst is not None else None
    if real is None:
        yield
        return

    proxy = _DedupRoutes(real)
    try:
        inst.routes = proxy
        yield
    finally:
        inst.routes = real


def _build():
    with _dedup_routes():
        from .vendor.ltx_director import LTXDirector
        from .vendor.ltx_director_guide import LTXDirectorGuide, LTXDirectorCropGuides
        from .vendor.latent_slice import CleanLatentSlice
        from .vendor.ltx_chunk_writer import LTXChunkWriter, LTXChunkAssembler

    def _rebrand(base, node_id, display_name, description=None):
        """Subclass `base`, changing only its schema identity."""

        class _Station(base):  # type: ignore[misc, valid-type]
            @classmethod
            def define_schema(cls):
                schema = super().define_schema()
                try:
                    schema.node_id = node_id
                    schema.display_name = display_name
                    schema.category = "LTX Director Station"
                    if description:
                        schema.description = description
                except Exception as exc:  # pragma: no cover - defensive
                    log.warning("[LTX Director Station] schema rename failed for %s: %s", node_id, exc)
                return schema

        _Station.__name__ = node_id
        _Station.__qualname__ = node_id
        return _Station

    specs = [
        (LTXDirectorGuide, "LTXDirectorGuideStation", "LTX Director Guide (Station)", None),
        (LTXDirectorCropGuides, "LTXDirectorCropGuidesStation", "LTX Director Crop Guides (Station)", None),
        (CleanLatentSlice, "CleanLatentSliceStation", "Clean Latent Slice (Station)", None),
        (LTXChunkWriter, "LTXChunkWriterStation", "LTX Chunk Writer (Station)", None),
        (LTXChunkAssembler, "LTXChunkAssemblerStation", "LTX Chunk Assembler (Station)", None),
    ]

    for base, node_id, display_name, desc in specs:
        try:
            NODE_CLASS_MAPPINGS[node_id] = _rebrand(base, node_id, display_name, desc)
            NODE_DISPLAY_NAME_MAPPINGS[node_id] = display_name
        except Exception as exc:
            log.warning("[LTX Director Station] could not register %s: %s", node_id, exc)

    # All-in-One: the whole pipeline inside one node (H3-style single node).
    try:
        from .vendor.ltx_director import _execute_comfy_node, _unpack
        from .aio import build_aio

        aio_cls = build_aio(LTXDirector, LTXDirectorGuide, LTXDirectorCropGuides,
                            _execute_comfy_node, _unpack)
        NODE_CLASS_MAPPINGS["LTXDirectorStationAIO"] = aio_cls
        NODE_DISPLAY_NAME_MAPPINGS["LTXDirectorStationAIO"] = "LTX Director Station (All-in-One)"
    except Exception as exc:
        log.warning("[LTX Director Station] All-in-One node not registered: %s", exc)

    # Second-pass latent upscale + refine + tiled decode + RTX super resolution.
    up_cls = None
    try:
        from .vendor.ltx_director import _execute_comfy_node, _unpack
        from .upscale import build_upscale

        up_cls = build_upscale(_execute_comfy_node, _unpack)
        NODE_CLASS_MAPPINGS["LTXDirectorStationUpscale"] = up_cls
        NODE_DISPLAY_NAME_MAPPINGS["LTXDirectorStationUpscale"] = "LTX Director Station Upscale (4K)"
    except Exception as exc:
        log.warning("[LTX Director Station] Upscale node not registered: %s", exc)

    # Same 4K chain, but entered from IMAGES instead of a latent, so it can be
    # driven by the MiniMax H3 Director or any other frame source. It delegates
    # to up_cls, hence the dependency on the block above.
    if up_cls is not None:
        try:
            from .video_upscale import build_video_upscale

            vup_cls = build_video_upscale(up_cls)
            NODE_CLASS_MAPPINGS["LTXStationVideoUpscale"] = vup_cls
            NODE_DISPLAY_NAME_MAPPINGS["LTXStationVideoUpscale"] = (
                "LTX Station Video Upscale (4K, from images)")
        except Exception as exc:
            log.warning("[LTX Director Station] Video Upscale node not registered: %s", exc)

    log.info(
        "[LTX Director Station] registered %d nodes: %s",
        len(NODE_CLASS_MAPPINGS), ", ".join(sorted(NODE_CLASS_MAPPINGS)),
    )


try:
    _build()
except Exception as exc:  # pragma: no cover - never break ComfyUI startup
    log.exception("[LTX Director Station] failed to load: %s", exc)

# HTTP endpoints the vendored timeline UI calls. Registered defensively so the
# pack works standalone but does not collide with an installed copy of the
# original MiniMax H3 Director.
try:
    from . import routes as _routes
    _routes.register()
except Exception as exc:  # pragma: no cover
    log.warning("[LTX Director Station] UI routes not registered: %s", exc)
