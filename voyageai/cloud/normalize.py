"""Voyage container response envelope normalization.

Every cloud marketplace (SageMaker today; Azure and GCP later) runs the same
Voyage serving containers, so the envelope quirks, and their fixes, are shared
here. The Voyage API response is authoritative: a container body is reshaped to
the exact same envelope, so callers cannot tell which backend served the call.
Providers apply these helpers from their transport's response handler.

Kept in lockstep with the TypeScript SDK's ``src/cloud/normalize.ts``.
"""

from typing import Any, Dict, List, Sequence, Tuple

#: Top-level response keys the Voyage API emits, per response type. Serving
#: containers add runtime telemetry keys the API never returns (such as
#: ``inference_ms`` or ``total_embed_ms``); these lists drop them. Nested values
#: pass through untouched.
EMBED_RESPONSE_KEYS: Tuple[str, ...] = ("object", "data", "model", "usage")
RERANK_RESPONSE_KEYS: Tuple[str, ...] = ("object", "data", "model", "usage")
CONTEXTUALIZED_RESPONSE_KEYS: Tuple[str, ...] = (
    "object",
    "data",
    "model",
    "chunker_version",
    "usage",
)

#: Usage keys the Voyage API always reports on a multimodal response (0 when absent).
_MULTIMODAL_USAGE_KEYS = ("text_tokens", "image_pixels", "video_pixels")


def strip_unknown_top_level_keys(body: Any, allowed: Sequence[str]) -> Any:
    """Drop top-level keys not in ``allowed``. Returns ``body`` itself when
    nothing is dropped or it is not a JSON object."""
    if not isinstance(body, dict):
        return body
    if all(key in allowed for key in body):
        return body
    return {key: value for key, value in body.items() if key in allowed}


def _normalize_embedding_items(items: List[Any]) -> Tuple[List[Any], bool]:
    """Wrap bare items and backfill ``text: null`` on embedding items."""
    changed = False
    out = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            # Legacy containers (e.g. the voyage-multimodal-3 package) return bare
            # embeddings: a float list, or a base64 string when base64 encoding was
            # requested. Base64 stays encoded so the client's decode step still runs.
            item = {"object": "embedding", "embedding": item, "index": index}
            changed = True
        if "text" not in item:
            item = {**item, "text": None}
            changed = True
        out.append(item)
    return out, changed


def normalize_embedding_body(body: Any, multimodal: bool) -> Any:
    """Transform a container embed / multimodal response body into the exact
    Voyage API envelope:

    1. drop container-only top-level telemetry keys;
    2. wrap bare ``data`` items in the ``{object, embedding, index}`` item;
    3. add ``text: null`` to every data item (the API always includes it);
    4. for multimodal, backfill the usage keys the API always reports
       (``0``), which older containers omit.

    Bodies already matching the API shape are returned unchanged.
    """
    stripped = strip_unknown_top_level_keys(body, EMBED_RESPONSE_KEYS)
    if not isinstance(stripped, dict):
        return stripped
    out: Dict[str, Any] = dict(stripped)
    mutated = stripped is not body

    items = stripped.get("data")
    if isinstance(items, list):
        new_items, changed = _normalize_embedding_items(items)
        if changed:
            out["data"] = new_items
            mutated = True

    usage = stripped.get("usage")
    if multimodal and isinstance(usage, dict):
        missing = {key: 0 for key in _MULTIMODAL_USAGE_KEYS if key not in usage}
        if missing:
            out["usage"] = {**usage, **missing}
            mutated = True

    return out if mutated else body
