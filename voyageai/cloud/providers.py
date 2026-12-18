"""The provider seam: how a non-Voyage-API backend plugs into the SDK.

Any backend other than the Voyage API (AWS SageMaker today, Azure or GCP later)
is a *provider*: an object that maps a model name to a :class:`Transport`. A
transport makes one backend endpoint look like the Voyage API at the HTTP
level: where to send the request, how to sign it, and how to turn the backend's
response into the response the Voyage API would have sent. Everything else
(serialization, retries, timeouts, logging, typed errors) stays with the
regular request layer (``APIRequestor``), unchanged.

A client gets its provider in one of two ways:

* in code: ``voyageai.Client(provider=SageMakerProvider(region="us-east-1"))``,
  or a provider-specific client such as :class:`voyageai.SageMakerClient`;
* from the environment: ``VOYAGE_CLOUD_PROVIDER=aws`` (see
  :mod:`voyageai.cloud.env_provider`).

Without either, every call goes to the Voyage API exactly as before.

Kept in lockstep with the TypeScript SDK's ``src/cloud/providers.ts``.
"""

import enum
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    runtime_checkable,
)

from voyageai.error import VoyageError


class Operation(str, enum.Enum):
    """A client operation a transport may serve. The value is the Voyage API
    path segment, so the default request path of an operation is ``/{value}``."""

    EMBED = "embeddings"
    CONTEXTUALIZED_EMBED = "contextualizedembeddings"
    RERANK = "rerank"
    MULTIMODAL_EMBED = "multimodalembeddings"


@runtime_checkable
class AuthStrategy(Protocol):
    """Decides the final header set emitted for a request.

    Receives the headers the request layer assembled (without the Voyage API
    ``Authorization`` header) and returns the ones to send, so a strategy can
    add, replace, or drop any of them. Called once per attempt, so every retry
    is signed afresh. Nothing changes the headers or the body afterwards: a
    signing strategy (SigV4) covers them with its signature.
    """

    def build_headers(
        self, method: str, url: str, data: Optional[bytes], headers: Dict[str, str]
    ) -> Dict[str, str]: ...


class VoyageApiResponse(NamedTuple):
    """A backend response re-expressed as the response the Voyage API would have sent."""

    status: int
    #: JSON body: the Voyage response envelope on success, a ``{"detail": ...}``
    #: error body otherwise. ``None`` for an empty body.
    body: Any


#: Translates a raw backend response ``(status, parsed_body, headers)`` into a
#: :class:`VoyageApiResponse`. It must not raise: whatever it returns is handed
#: to the request layer as if the Voyage API had sent it, so the returned status
#: decides retries (429, 502, 503, 504) and the error class, exactly as for the
#: Voyage API. ``parsed_body`` is the decoded JSON, the raw text when the body is
#: not JSON, or ``None`` when it is empty.
ResponseHandler = Callable[[int, Any, Mapping[str, str]], VoyageApiResponse]


@dataclass(frozen=True)
class Transport:
    """Everything the request layer needs to talk to one resolved backend endpoint.

    Field semantics are shared with the TypeScript SDK's ``Transport``.

    Attributes:
        base_url: Absolute base URL of the endpoint; the request path is appended.
        auth: Header/signing strategy for this endpoint.
        response_handler: Response translator. ``None`` keeps the response as
            is, for a backend that already speaks the Voyage API.
        path: Fixed request path for all operations (e.g. SageMaker's
            ``/invocations``). ``None`` keeps the per-operation Voyage API path.
        paths: Per-operation path overrides; win over ``path``.
        request_adapter: Optional hook reshaping the JSON body before it is
            serialized, for backends whose wire format deviates from the Voyage
            API. ``None`` sends the Voyage API body unchanged.
    """

    base_url: str
    auth: AuthStrategy
    response_handler: Optional[ResponseHandler] = None
    path: Optional[str] = None
    paths: Optional[Mapping[Operation, str]] = None
    request_adapter: Optional[Callable[[Operation, Dict[str, Any]], Dict[str, Any]]] = None

    def path_for(self, operation: Operation) -> str:
        """Request path of ``operation``: ``paths`` > ``path`` > the Voyage API path."""
        if self.paths is not None and operation in self.paths:
            return self.paths[operation]
        if self.path is not None:
            return self.path
        return f"/{operation.value}"


@runtime_checkable
class Provider(Protocol):
    """Routes model names to transports.

    ``resolve`` returns ``None`` when the provider knowingly does not serve a
    model, which sends the call to the Voyage API silently (under the normal API
    key rules). It raises :class:`ProviderResolutionError` when it *should* have
    served the model but could not. For a provider passed in code, the client
    turns that into a Voyage API fallback (warned once per model) if a Voyage API
    key is configured, and re-raises otherwise. For a provider chosen by
    ``VOYAGE_CLOUD_PROVIDER`` it always re-raises. Any other exception propagates
    unchanged.

    Resolution runs once per call, outside the retry loop, possibly on a worker
    thread, and is expected to be cached by the provider; the first resolution
    may perform network I/O (endpoint discovery).
    """

    #: Provider alias used in the fallback warning (e.g. ``"aws"``).
    name: str

    def resolve(self, model: str) -> Optional[Transport]: ...


class ProviderResolutionError(VoyageError):
    """Raised by :meth:`Provider.resolve` when the provider should have served a
    model but could not: no endpoint, an ambiguous match, or a permission failure
    during discovery.

    This is the ONLY error the client downgrades to a Voyage API fallback, and
    only for a provider passed in code (never for one chosen by
    ``VOYAGE_CLOUD_PROVIDER``). A real 400/401 returned by an endpoint is an
    :class:`~voyageai.error.InvalidRequestError` /
    :class:`~voyageai.error.AuthenticationError` instead and always propagates.

    Attributes:
        kind: ``"invalid_request"`` (no or ambiguous endpoint) or
            ``"authentication"`` (credentials rejected during discovery).
    """

    def __init__(self, message: str, kind: str = "invalid_request") -> None:
        super().__init__(message)
        self.kind = kind

    def __reduce__(self):
        return (type(self), (self._message, self.kind))
