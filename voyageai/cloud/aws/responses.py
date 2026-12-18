"""SageMaker response handling.

Success bodies are normalized to the exact Voyage API envelope, and failures
are re-expressed as the error response the Voyage API would have sent: a status
the request layer and its retry loop act on, and a ``{"detail": ...}`` body
whose message always names the endpoint and region (the original SageMaker body
is kept as ``sagemaker_error``). The request layer then raises its usual typed
error for that status (``InvalidRequestError`` for 400, ``AuthenticationError``
for 401, ``RateLimitError`` for 429, ``ServerError`` for 500,
``ServiceUnavailableError`` for 502/503/504, ``APIError`` otherwise).

Retries follow the *mapped* status: ``ThrottlingException`` (429) and
``ModelNotReadyException`` / ``ServiceUnavailable`` (503) are retried like the
Voyage API's own, while a container-side 4xx wrapped in a 424 ``ModelError`` is
not.

The handler is built per resolved model, so the model name decides which
normalization applies: ``rerank-*`` models only rerank, ``voyage-context-*``
models only contextualize, ``voyage-multimodal-*`` models only serve
multimodal embeddings, everything else embeds.

Kept in lockstep with the TypeScript SDK's ``src/cloud/aws/responses.ts`` and
``errors.ts``.
"""

from typing import Any, Mapping, Optional, Sequence

from voyageai.cloud.normalize import (
    CONTEXTUALIZED_RESPONSE_KEYS,
    RERANK_RESPONSE_KEYS,
    normalize_embedding_body,
    strip_unknown_top_level_keys,
)
from voyageai.cloud.providers import ResponseHandler, VoyageApiResponse

_STANDARD_STATUS_HINT = {
    400: "invalid request",
    401: "authentication error",
    422: "malformed request",
    429: "rate limit exceeded",
}

_AUTH_ERROR_CODES = frozenset(
    {
        "InvalidSignatureException",
        "ExpiredTokenException",
        "UnrecognizedClientException",
        "AccessDeniedException",
    }
)
_VALIDATION_ERROR_CODES = frozenset({"ValidationError", "ValidationException"})


def _field(body: Any, keys: Sequence[str]) -> Optional[str]:
    if not isinstance(body, dict):
        return None
    for key in keys:
        value = body.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def _header(headers: Mapping[str, str], name: str) -> Optional[str]:
    value = headers.get(name)
    if value is None:
        lowered = name.lower()
        for key, candidate in headers.items():
            if key.lower() == lowered:
                return candidate
    return value


def map_sagemaker_error(
    endpoint_name: str,
    region: str,
    status: int,
    body: Any,
    headers: Mapping[str, str],
) -> VoyageApiResponse:
    """Map a non-2xx SageMaker response onto a Voyage API error response.

    Detection uses the JSON error body (``ErrorCode`` / ``__type`` / ``Message``
    / ``OriginalStatusCode`` / ``OriginalMessage``) and the ``x-amzn-ErrorType``
    header.
    """
    suffix = f" (endpoint '{endpoint_name}', region '{region}')"

    error_type = _field(body, ("ErrorCode", "__type")) or _header(headers, "x-amzn-ErrorType")
    # `__type` is `namespace#ErrorName`; `x-amzn-ErrorType` is `ErrorName:http://...`.
    error_code = (error_type or "").split("#")[-1].split(":")[0]
    message = _field(body, ("Message", "message", "OriginalMessage", "detail"))

    def respond(mapped_status: int, detail: str) -> VoyageApiResponse:
        return VoyageApiResponse(
            mapped_status,
            {"detail": detail} if body is None else {"detail": detail, "sagemaker_error": body},
        )

    def mk(mapped_status: int, text: str) -> VoyageApiResponse:
        return respond(mapped_status, text + suffix)

    # 424 ModelError: re-map using the container's original status and message.
    if status == 424 or error_code == "ModelError":
        try:
            original_status = int(_field(body, ("OriginalStatusCode",)) or 0)
        except ValueError:
            original_status = 0
        original_message = _field(body, ("OriginalMessage", "Message")) or "model error"
        hint = _STANDARD_STATUS_HINT.get(original_status, "model error")
        return mk(original_status or status, f"SageMaker {hint}: {original_message}")

    # Throttling: a rate-limit status, so the retry loop retries it.
    if error_code == "ThrottlingException" or status == 429:
        return mk(429, "SageMaker throttling / rate limit exceeded")

    # Missing endpoint: the runtime reports `ErrorCode: NO_SUCH_ENDPOINT`; other
    # paths phrase it as a validation error naming the endpoint.
    lowered = (message or "").lower()
    validation_not_found = error_code in _VALIDATION_ERROR_CODES and any(
        marker in lowered for marker in ("not found", "could not", "does not exist")
    )
    if error_code == "NO_SUCH_ENDPOINT" or validation_not_found:
        return respond(
            status or 400, f"SageMaker endpoint '{endpoint_name}' not found in region '{region}'."
        )
    if error_code in _VALIDATION_ERROR_CODES:
        return mk(status or 400, f"SageMaker validation error: {message or 'invalid request'}")

    # Credential / signature failures.
    if status == 403 or error_code in _AUTH_ERROR_CODES:
        return mk(status or 403, f"SageMaker authentication error: {message or error_code}")

    # Model not ready is retryable; other 500s are server errors.
    if error_code == "ModelNotReadyException":
        return mk(503, "SageMaker model not ready")
    if status in (502, 503, 504) or error_code == "ServiceUnavailable":
        return mk(status or 503, "SageMaker service unavailable")
    if status == 500 or error_code == "InternalFailure":
        return mk(500, f"SageMaker internal failure: {message or 'server error'}")

    return mk(status, f"SageMaker request failed: {message or error_code or 'unknown error'}")


def _model_family(model: str) -> str:
    name = model.lower()
    if name.startswith("rerank"):
        return "rerank"
    if "context" in name:
        return "contextualized"
    if "multimodal" in name:
        return "multimodal"
    return "embed"


def _normalize_success_body(family: str, body: Any) -> Any:
    if family == "rerank":
        return strip_unknown_top_level_keys(body, RERANK_RESPONSE_KEYS)
    if family == "contextualized":
        return strip_unknown_top_level_keys(body, CONTEXTUALIZED_RESPONSE_KEYS)
    return normalize_embedding_body(body, multimodal=family == "multimodal")


def sagemaker_response_handler(model: str, endpoint_name: str, region: str) -> ResponseHandler:
    """Build the transport response handler for one resolved model/endpoint pair."""
    family = _model_family(model)

    def handle(status: int, body: Any, headers: Mapping[str, str]) -> VoyageApiResponse:
        if 200 <= status < 300:
            return VoyageApiResponse(status, _normalize_success_body(family, body))
        return map_sagemaker_error(endpoint_name, region, status, body, headers)

    return handle
