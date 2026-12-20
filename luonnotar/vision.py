"""Static-image input adapter for the Muse Glimmer 1.5 vision projector.

The numerical encoder lives in ``muse_vision_ref`` (a NumPy reference).  This
module turns OpenAI/CLI image content into the prompt layout documented by the
official processor: each bare <|patch|> (200092) becomes
[<|image_start|>=200080] + N * [200092] + [<|image_end|>=200081], and the N patch
rows are fed as embedding overrides through CoreSession.eval_mixed.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_START_ID = 200080
IMAGE_END_ID = 200081
IMAGE_TOKEN_ID = 200092

_IMAGE_PART_TYPES = ("image", "input_image", "image_url")
_VIDEO_PART_TYPES = ("video", "input_video", "video_url")


def find_mmproj_path(gguf_path: str | Path) -> Path | None:
    """Find a single mmproj-*.gguf next to the main model (or LUONNOTAR_MMPROJ)."""
    import os

    import importlib

    if os.environ.get("LUONNOTAR_MMPROJ"):
        p = Path(os.environ["LUONNOTAR_MMPROJ"]).expanduser()
        return p if p.is_file() else None
    parent = Path(gguf_path).resolve().parent
    candidates = sorted(p for p in parent.glob("*.gguf") if "mmproj" in p.name.lower())
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Prefer the exact official auxiliary name when several files exist.
        preferred = [p for p in candidates if p.name.startswith("mmproj-")]
        if len(preferred) == 1:
            return preferred[0]
    return None


def _load_pil_image(value: Any):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        for key in ("image_path", "path", "url", "image_url", "image"):
            if key in value:
                return _load_pil_image(value[key])
        raise ValueError("image part has no image_path/url/image key")
    if isinstance(value, Path):
        return Image.open(value)
    if not isinstance(value, str):
        return value
    if value.startswith("data:"):
        try:
            header, payload = value.split(",", 1)
        except ValueError as exc:
            raise ValueError("malformed image data URL") from exc
        if ";base64" not in header:
            raise ValueError("image data URL must be base64 encoded")
        raw = base64.b64decode(payload, validate=False)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if value.startswith("http://") or value.startswith("https://"):
        raise ValueError("remote image URLs are disabled; use a data: URL, a local path, or CLI --image")
    p = Path(value)
    if p.is_file():
        return Image.open(p)
    raise ValueError(f"image not found or unsupported source: {value[:96]!r}")


def extract_image_sources(messages: list[dict[str, Any]]) -> list[Any]:
    """Return image sources in prompt order, rejecting video/unsupported parts."""
    sources: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("message content list entries must be objects")
            ptype = part.get("type", "")
            if ptype in _VIDEO_PART_TYPES:
                raise ValueError("video input is not supported in this build; static images only")
            if ptype not in _IMAGE_PART_TYPES:
                continue
            if ptype == "image_url":
                value = part.get("image_url")
            elif ptype == "input_image":
                value = part.get("image_url", part.get("image"))
            else:
                value = part.get("image_path", part.get("image_url", part.get("image", part.get("url"))))
            if value is None:
                raise ValueError("image part is missing its source")
            sources.append(value)
    return sources


def expand_image_prompt(
    prompt_ids: list[int],
    image_sources: list[Any],
    vision_encoder: Any,
    n_embd: int,
    *,
    max_image_tokens: int = 4096,
) -> tuple[list[int], np.ndarray | None, np.ndarray | None, list[dict[str, Any]]]:
    """Expand <|patch|> placeholders and build the embedding override matrix."""
    placeholders = [i for i, tok in enumerate(prompt_ids) if int(tok) == IMAGE_TOKEN_ID]
    if len(placeholders) != len(image_sources):
        raise ValueError(
            f"prompt has {len(placeholders)} <|patch|> placeholders but {len(image_sources)} image parts"
        )
    if not placeholders:
        return list(prompt_ids), None, None, []

    results = []
    for source in image_sources:
        image = _load_pil_image(source)
        result = vision_encoder.encode_image(image, max_image_tokens=int(max_image_tokens))
        emb = np.ascontiguousarray(result.embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[1] != int(n_embd):
            raise ValueError(f"vision embeddings shape mismatch: {emb.shape}, expected [N,{n_embd}]")
        results.append(result)

    out_ids: list[int] = []
    layouts: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    image_index = 0
    for tok in prompt_ids:
        if int(tok) == IMAGE_TOKEN_ID:
            result = results[image_index]
            emb = np.asarray(result.embeddings, dtype=np.float32)
            n = int(emb.shape[0])
            out_ids.append(IMAGE_START_ID)
            span_start = len(out_ids)
            out_ids.extend([IMAGE_TOKEN_ID] * n)
            spans.append((span_start, n))
            out_ids.append(IMAGE_END_ID)
            layouts.append(dict(result.layout))
            image_index += 1
        else:
            out_ids.append(int(tok))

    embeddings = np.zeros((len(out_ids), int(n_embd)), dtype=np.float32)
    mask = np.zeros(len(out_ids), dtype=np.uint8)
    for image_index, (start, n) in enumerate(spans):
        emb = np.asarray(results[image_index].embeddings, dtype=np.float32)
        embeddings[start:start + n] = emb
        mask[start:start + n] = 1
    return out_ids, embeddings, mask, layouts
