"""Runs a :class:`~voyageai.cloud.providers.Transport` underneath ``APIRequestor``.

The request layer already does everything a provider call needs: request
serialization, retries, timeouts, sessions and proxies, logging, response
parsing and typed errors. So a transport plugs in underneath it. The request
layer builds a Voyage API request, and the helpers here re-target it at the
backend endpoint, sign it, and translate the backend's answer back into a Voyage
API response. They are shared by the sync and async paths.

``prepare_request`` runs once per attempt (each tenacity retry re-enters the
request layer), so each retry is signed afresh, and a translated 429/502/503/504
is retried exactly like one from the Voyage API.

Kept in lockstep with the TypeScript SDK's ``src/cloud/transport-fetch.ts``.
"""

import json
from json import JSONDecodeError
from typing import Any, Dict, Mapping, Optional, Tuple

from requests.structures import CaseInsensitiveDict

from voyageai.cloud.providers import Operation, Transport

#: Stands in for the Voyage API key on provider calls, so building the request
#: headers never fails for a keyless client. The ``Authorization`` header it
#: produces is dropped before the request leaves; the provider signs instead.
PROVIDER_CALL_API_KEY = "voyageai-provider-call"

_OPERATION_BY_SEGMENT = {operation.value: operation for operation in Operation}


def operation_for(path: str) -> Operation:
    """The operation of a Voyage API request path such as ``/embeddings``."""
    segment = path.rstrip("/").rsplit("/", 1)[-1]
    try:
        return _OPERATION_BY_SEGMENT[segment]
    except KeyError:
        raise ValueError(f"No provider operation for request path '{path}'.") from None


def join_url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + (path if path.startswith("/") else "/" + path)


def prepare_request(
    transport: Transport,
    path: str,
    params: Optional[Dict[str, Any]],
    headers: Dict[str, str],
) -> Tuple[str, Dict[str, str], bytes]:
    """Turn a Voyage API POST into the request for the transport's endpoint.

    Args:
        transport: The resolved backend endpoint.
        path: The Voyage API path of the request (``/embeddings``, ...).
        params: The JSON body the Voyage API would receive.
        headers: The filtered headers the request layer built for the Voyage API.

    Returns:
        ``(url, headers, data)`` ready to send. The headers are the signer's
        final set: nothing may change them or the body afterwards.
    """
    operation = operation_for(path)
    url = join_url(transport.base_url, transport.path_for(operation))

    body = dict(params or {})
    if transport.request_adapter is not None:
        body = transport.request_adapter(operation, body)
    data = json.dumps(body).encode()

    # The Voyage API bearer token must never reach another backend.
    forwarded = {k: v for k, v in headers.items() if k.lower() not in ("authorization", "host")}
    forwarded["Content-Type"] = "application/json"
    # Sign last: the signature covers the exact headers and bytes sent.
    signed = transport.auth.build_headers("post", url, data, forwarded)
    return url, {k: v for k, v in signed.items() if k.lower() != "host"}, data


def _parse_body(rbody: str) -> Any:
    if not rbody:
        return None
    try:
        return json.loads(rbody)
    except (JSONDecodeError, ValueError):
        return rbody


def translate_response(
    transport: Transport, rbody: str, rcode: int, rheaders: Mapping[str, str]
) -> Tuple[str, int, Mapping[str, str]]:
    """Re-express a backend response as the Voyage API response the request
    layer expects. Identity when the transport has no response handler."""
    handler = transport.response_handler
    if handler is None:
        return rbody, rcode, rheaders

    status, body = handler(rcode, _parse_body(rbody), rheaders)
    # Anything outside 200..599 is not a status the Voyage API could have sent.
    if not isinstance(status, int) or not 200 <= status <= 599:
        status = 502

    headers: CaseInsensitiveDict = CaseInsensitiveDict(rheaders)
    for name in ("Content-Length", "Content-Encoding"):
        headers.pop(name, None)
    headers["Content-Type"] = "application/json"
    return ("" if body is None else json.dumps(body)), status, headers
