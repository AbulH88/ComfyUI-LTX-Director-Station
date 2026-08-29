"""
Server routes for the vendored H3-style timeline UI.

The interface in ./js is MiniMax H3 Director's editor (Apache-2.0). It talks to a
handful of `/minimax/director/*` HTTP endpoints. This module implements them so
the pack is SELF-CONTAINED: the original ComfyUI_MiniMaxH3_Director does not need
to be installed.

Implemented for real (everything the timeline needs to work):
    GET  /minimax/director/list_input_media   media library listing
    POST /minimax/director/upload_chunk       chunked upload into input/
    POST /minimax/director/image_b64          thumbnail / preview data

Answered with a clear "unsupported" response (MiniMax-only features that have no
LTX equivalent -- prompt enhancement via a local LLM, PySceneDetect shot
detection, H3's two-pass cache, reference-audio extraction). The UI degrades
gracefully rather than erroring:
    detect_shots, probe_video, extract_frames, enhance, enhance_models,
    get_template, unload_model, unload_ollama, first_pass_cache_status,
    extract_reference_audio, prepare_reference_audio_chunk

Routes are registered only if nothing has claimed the path yet, so this coexists
with an installed copy of the original pack.
"""

from __future__ import annotations

import base64
import logging
import os
import shutil

import folder_paths
from aiohttp import web

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpg", ".mpeg", ".mts", ".ts"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}

CHUNK_ROOT = os.path.join(folder_paths.get_temp_directory(), "ltx_station_chunks")

_UNSUPPORTED_MSG = (
    "This is a MiniMax H3 feature with no LTX equivalent, so LTX Director Station "
    "does not implement it."
)


def _exts_for(kind: str):
    kind = str(kind or "").strip().lower()
    if kind == "image":
        return IMAGE_EXTS
    if kind == "video":
        return VIDEO_EXTS
    if kind == "audio":
        return AUDIO_EXTS
    if kind == "reference_audio":
        return AUDIO_EXTS | VIDEO_EXTS
    raise ValueError("kind must be image, video, audio or reference_audio")


def _peek_image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def _safe_basename(value):
    name = os.path.basename(str(value or "")).strip()
    return name.replace("\\", "").replace("/", "") or "upload.bin"


def _resolve_input(filename):
    """Resolve a name under the input dir, refusing anything that escapes it."""
    root = os.path.abspath(folder_paths.get_input_directory())
    path = os.path.abspath(os.path.join(root, str(filename or "").replace("\\", "/")))
    if not path.startswith(root + os.sep) and path != root:
        return None
    return path


# --------------------------------------------------------------------------
# real handlers
# --------------------------------------------------------------------------

async def list_input_media(request):
    try:
        exts = _exts_for(request.query.get("kind"))
    except ValueError as exc:
        return web.Response(status=400, text=str(exc))

    input_dir = folder_paths.get_input_directory()
    items = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in exts:
                continue
            abs_path = os.path.join(root, name)
            try:
                stat = os.stat(abs_path)
                rel = os.path.relpath(abs_path, input_dir).replace("\\", "/")
            except (OSError, ValueError):
                continue
            if rel.startswith(".."):
                continue
            sub = os.path.dirname(rel).replace("\\", "/")
            w, h = _peek_image_size(abs_path) if ext in IMAGE_EXTS else (0, 0)
            items.append({
                "name": name,
                "fileName": name,
                "relPath": rel,
                "subfolder": "" if sub == "." else sub,
                "type": "input",
                "modified": float(stat.st_mtime),
                "width": w,
                "height": h,
                "mediaKind": "video" if ext in VIDEO_EXTS else (
                    "audio" if ext in AUDIO_EXTS else "image"),
            })
    items.sort(key=lambda i: (-i["modified"], i["relPath"]))
    return web.json_response({"items": items})


async def upload_chunk(request):
    try:
        post = await request.post()
    except Exception as exc:
        return web.Response(status=400, text=f"Invalid upload: {exc}")

    upload_id = str(post.get("upload_id") or "").strip()
    filename = _safe_basename(post.get("filename"))
    chunk = post.get("chunk")
    if not upload_id or chunk is None:
        return web.Response(status=400, text="Missing upload_id or chunk.")
    if ".." in upload_id or "/" in upload_id or "\\" in upload_id:
        return web.Response(status=400, text="Invalid upload_id.")

    try:
        idx = int(post.get("chunk_index", 0))
        total = int(post.get("total_chunks", 1))
    except (TypeError, ValueError):
        return web.Response(status=400, text="Invalid chunk index.")
    if total < 1 or idx < 0 or idx >= total:
        return web.Response(status=400, text="Chunk index out of range.")

    session_dir = os.path.join(CHUNK_ROOT, upload_id)
    os.makedirs(session_dir, exist_ok=True)
    with open(os.path.join(session_dir, f"{idx:06d}.part"), "wb") as out:
        while True:
            block = chunk.file.read(1024 * 1024)
            if not block:
                break
            out.write(block)

    if idx + 1 < total:
        return web.json_response({"status": "ok", "chunk_index": idx})

    input_dir = folder_paths.get_input_directory()
    out_path = os.path.join(input_dir, filename)
    if os.path.exists(out_path):
        stem, ext = os.path.splitext(filename)
        for n in range(1, 1000):
            cand = f"{stem}_{n}{ext}"
            if not os.path.exists(os.path.join(input_dir, cand)):
                filename, out_path = cand, os.path.join(input_dir, cand)
                break

    try:
        with open(out_path, "wb") as out:
            for i in range(total):
                part = os.path.join(session_dir, f"{i:06d}.part")
                if not os.path.isfile(part):
                    return web.Response(status=400, text=f"Missing chunk {i}.")
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, out)
    finally:
        shutil.rmtree(session_dir, ignore_errors=True)

    log.info("[LTX Director Station] uploaded to input/: %s", filename)
    return web.json_response({"name": filename, "subfolder": "", "type": "input"})


async def image_b64(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    filename = data.get("filename") or data.get("imageFile") or ""
    path = _resolve_input(filename)
    if not path or not os.path.isfile(path):
        return web.json_response({"error": f"not found: {filename}"}, status=404)
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)

    ext = os.path.splitext(path)[1].lower()
    mime = {".png": "png", ".webp": "webp", ".gif": "gif",
            ".bmp": "bmp", ".tif": "tiff", ".tiff": "tiff"}.get(ext, "jpeg")
    b64 = base64.b64encode(raw).decode("ascii")
    return web.json_response({"image": f"data:image/{mime};base64,{b64}"})


def _unsupported(name):
    async def handler(request):
        return web.json_response(
            {"error": f"{name}: {_UNSUPPORTED_MSG}", "unsupported": True},
            status=501,
        )
    return handler


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------

_REAL = [
    ("GET", "/minimax/director/list_input_media", list_input_media),
    ("POST", "/minimax/director/upload_chunk", upload_chunk),
    ("POST", "/minimax/director/image_b64", image_b64),
]

_STUBS = [
    ("POST", "/minimax/director/detect_shots"),
    ("POST", "/minimax/director/probe_video"),
    ("GET", "/minimax/director/probe_video"),
    ("POST", "/minimax/director/extract_frames"),
    ("POST", "/minimax/director/enhance"),
    ("POST", "/minimax/director/enhance_models"),
    ("POST", "/minimax/director/get_template"),
    ("POST", "/minimax/director/unload_model"),
    ("POST", "/minimax/director/unload_ollama"),
    ("POST", "/minimax/director/first_pass_cache_status"),
    ("POST", "/minimax/director/extract_reference_audio"),
    ("POST", "/minimax/director/prepare_reference_audio_chunk"),
]


def register():
    """Register any route the original pack has not already claimed."""
    try:
        from server import PromptServer
    except Exception:
        return 0

    inst = getattr(PromptServer, "instance", None)
    routes = getattr(inst, "routes", None)
    if routes is None:
        return 0

    taken = set()
    for item in getattr(routes, "_items", []) or []:
        p, m = getattr(item, "path", None), getattr(item, "method", None)
        if p:
            taken.add((str(m).upper(), p))

    added = 0
    for method, path, handler in _REAL:
        if (method, path) in taken:
            continue
        getattr(routes, method.lower())(path)(handler)
        taken.add((method, path))
        added += 1
    for method, path in _STUBS:
        if (method, path) in taken:
            continue
        getattr(routes, method.lower())(path)(_unsupported(path.rsplit("/", 1)[-1]))
        taken.add((method, path))
        added += 1

    log.info("[LTX Director Station] registered %d UI route(s)", added)
    return added
