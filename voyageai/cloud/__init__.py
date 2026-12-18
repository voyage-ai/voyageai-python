"""Cloud providers: the provider seam and the per-cloud implementations.

A provider routes a model to a backend other than the Voyage API (AWS SageMaker
today). Its transport runs underneath the regular request layer, so retries,
timeouts, sessions, proxies, logging and typed errors behave exactly as for the
Voyage API. Cloud SDKs are never imported eagerly: each provider loads its SDK
on first use, so they stay optional for every application that does not use
that cloud.

Clients created without a ``provider`` argument pick their provider from
``VOYAGE_CLOUD_PROVIDER`` (see :mod:`voyageai.cloud.env_provider`), so code that
builds its own client, such as a LangChain or LlamaIndex integration, reaches a
cloud provider unchanged.
"""

from voyageai.cloud.env_provider import PROVIDER_ENV_VAR, environment_provider, provider_from_env
from voyageai.cloud.providers import (
    AuthStrategy,
    Operation,
    Provider,
    ProviderResolutionError,
    ResponseHandler,
    Transport,
    VoyageApiResponse,
)

# Resolved on first access: these import the SageMaker modules and the client
# classes, which must not load while ``voyageai`` itself is still importing.
_LAZY = {
    "SageMakerProvider": "voyageai.cloud.aws.provider",
    "SageMakerClient": "voyageai.cloud.aws.client",
    "AsyncSageMakerClient": "voyageai.cloud.aws.client",
}

__all__ = [
    "AuthStrategy",
    "Operation",
    "Provider",
    "ProviderResolutionError",
    "ResponseHandler",
    "Transport",
    "VoyageApiResponse",
    "PROVIDER_ENV_VAR",
    "environment_provider",
    "provider_from_env",
    *_LAZY,
]


def __getattr__(name: str):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name), name)
