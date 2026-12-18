"""SageMaker endpoint resolution: model name -> endpoint name.

Auto-discovery is the default. With only region and credentials configured,
``resolve(model)`` inspects the account's InService endpoints and identifies
each one by the Marketplace ``ProductId`` of its model package, mapped to a
canonical Voyage model name via the product map. The explicit ``endpoint_map``
is an optional override, consulted first and needing no AWS call.

Tie-breaks, among the matching endpoints, or among the unidentified ones when
none match (endpoints identified as *another* model are never considered): a
``voyageai:model`` endpoint tag first, then an endpoint name equal to
``normalize_name(model)``.

Results are cached per model for ``discovery_cache_ttl_in_seconds``: a found
endpoint and a :class:`ProviderResolutionError` (no endpoint, ambiguous match,
missing discovery permissions) alike. Without the second, every request for a
model with no endpoint would re-run ``ListEndpoints`` and the ``Describe*``
chain; with the first expiring, a replaced or deleted endpoint is noticed
without a restart. Other errors (throttling, network) are not cached.
Concurrent resolutions of the same model run discovery once.

Kept in lockstep with the TypeScript SDK's ``src/cloud/aws/resolver.ts``.
"""

import threading
import time
from typing import Dict, List, Mapping, Optional, Protocol, Tuple, Union

from voyageai.cloud.aws.config import normalize_name
from voyageai.cloud.providers import ProviderResolutionError


class SageMakerDiscovery(Protocol):
    """Discovery primitives, mirroring the SageMaker control-plane calls."""

    def list_in_service_endpoint_names(self) -> List[str]:
        """Paginated ``ListEndpoints`` with ``StatusEquals="InService"``."""
        ...

    def get_endpoint_product_id(self, endpoint_name: str) -> Optional[str]:
        """Marketplace ``ProductId`` of the endpoint's model package, through
        ``DescribeEndpoint -> DescribeEndpointConfig -> DescribeModel ->
        DescribeModelPackage``; ``None`` for a self-built model or package."""
        ...

    def get_endpoint_model_tag(self, endpoint_name: str) -> Optional[str]:
        """Value of the endpoint's ``voyageai:model`` tag, or ``None``."""
        ...


#: A cached resolution: the endpoint name, or ``(message, kind)`` of the error.
_Cached = Tuple[float, Union[str, Tuple[str, str]]]


class SageMakerEndpointResolver:
    """Resolves model names to endpoint names, with a TTL cache."""

    def __init__(
        self,
        region: str,
        endpoint_map: Mapping[str, str],
        discovery_cache_ttl_in_seconds: float,
        discovery: SageMakerDiscovery,
        product_map: Mapping[str, str],
        clock=time.monotonic,
    ) -> None:
        self._region = region
        self._endpoint_map = dict(endpoint_map)
        self._ttl = discovery_cache_ttl_in_seconds
        self._discovery = discovery
        self._product_map = product_map
        self._clock = clock
        self._cache: Dict[str, _Cached] = {}
        self._lock = threading.Lock()
        # One lock per model being resolved, so concurrent cold calls for the
        # same model run discovery once while other models proceed in parallel.
        self._model_locks: Dict[str, threading.Lock] = {}

    def resolve(self, model: str) -> str:
        """Resolve ``model`` to an endpoint name, or raise ``ProviderResolutionError``."""
        # Explicit overrides take precedence over discovery and need no AWS call.
        override = self._endpoint_map.get(model)
        if override is not None:
            return override

        cached = self._cached(model)
        if cached is not None:
            return cached
        with self._lock:
            model_lock = self._model_locks.setdefault(model, threading.Lock())
        with model_lock:
            # Another thread may have resolved the model while this one waited.
            cached = self._cached(model)
            if cached is not None:
                return cached
            try:
                endpoint = self._discover(model)
            except ProviderResolutionError as e:
                self._store(model, (e.user_message, e.kind))
                raise
            self._store(model, endpoint)
            return endpoint

    def _cached(self, model: str) -> Optional[str]:
        with self._lock:
            entry = self._cache.get(model)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._cache[model]
                return None
        if isinstance(value, tuple):
            # A fresh exception per raise, so tracebacks do not pile up.
            raise ProviderResolutionError(*value)
        return value

    def _store(self, model: str, value: Union[str, Tuple[str, str]]) -> None:
        with self._lock:
            self._cache[model] = (self._clock() + self._ttl, value)

    def _discover(self, model: str) -> str:
        normalized_model = normalize_name(model)
        all_endpoints = self._discovery.list_in_service_endpoint_names()

        # Identify each endpoint by its Marketplace ProductId and keep the ones
        # serving the requested model.
        candidates: List[str] = []
        unidentified: List[str] = []
        for endpoint_name in all_endpoints:
            product_id = self._discovery.get_endpoint_product_id(endpoint_name)
            mapped = self._product_map.get(product_id) if product_id is not None else None
            if mapped is None:
                unidentified.append(endpoint_name)
            elif normalize_name(mapped) == normalized_model:
                candidates.append(endpoint_name)

        if len(candidates) == 1:
            return candidates[0]

        pool = candidates if len(candidates) > 1 else unidentified
        tagged = [
            name
            for name in pool
            if normalize_name(self._discovery.get_endpoint_model_tag(name) or "")
            == normalized_model
        ]
        if len(tagged) == 1:
            return tagged[0]
        named = [name for name in pool if name == normalized_model]
        if len(named) == 1:
            return named[0]

        if len(candidates) > 1:
            raise self._ambiguous_error(model, candidates)
        raise self._no_candidate_error(model, all_endpoints)

    def _no_candidate_error(self, model: str, all_endpoints: List[str]) -> ProviderResolutionError:
        return ProviderResolutionError(
            f"No SageMaker endpoint found for model '{model}' in region '{self._region}'. "
            f"InService endpoints checked: {sorted(all_endpoints)}. The endpoint may serve a "
            "model that is not a recognized public Voyage listing (e.g. a self-built or "
            "internal package). Provide an explicit mapping via "
            f"endpoint_map={{'{model}': '<endpoint-name>'}}, or tag the endpoint with "
            f"voyageai:model={model}.",
            "invalid_request",
        )

    def _ambiguous_error(self, model: str, candidates: List[str]) -> ProviderResolutionError:
        return ProviderResolutionError(
            f"Multiple SageMaker endpoints serve model '{model}' in region '{self._region}': "
            f"{sorted(candidates)}. Disambiguate with an explicit "
            f"endpoint_map={{'{model}': '<endpoint-name>'}} entry, or tag exactly one endpoint "
            f"with voyageai:model={model}.",
            "invalid_request",
        )
