"""AWS SageMaker provider.

Importing this package never imports ``botocore``; the provider loads it on
first use, so ``pip install voyageai`` without the ``aws`` extra keeps working
unchanged. Install the extra with ``pip install "voyageai[aws]"``.
"""

from voyageai.cloud.aws.config import DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS, SageMakerConfig
from voyageai.cloud.aws.provider import SageMakerProvider

__all__ = [
    "DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS",
    "SageMakerConfig",
    "SageMakerProvider",
    "SageMakerClient",
    "AsyncSageMakerClient",
]


def __getattr__(name: str):
    # The client classes import voyageai.client, which may still be importing.
    if name in ("SageMakerClient", "AsyncSageMakerClient"):
        from voyageai.cloud.aws import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
