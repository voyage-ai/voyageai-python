"""The SageMaker clients: :class:`voyageai.Client` / :class:`voyageai.AsyncClient`
with the SageMaker provider already configured.

The constructor takes the SageMaker deployment settings the provider validates
plus the regular client options, so an application never assembles the provider
by hand. :class:`~voyageai.cloud.aws.provider.SageMakerProvider` stays public for
callers that compose a provider themselves, for example to share one across
clients.

Kept in lockstep with the TypeScript SDK's ``SageMakerVoyageAIClient``.
"""

from typing import Mapping, Optional

from voyageai.client import Client
from voyageai.client_async import AsyncClient
from voyageai.cloud.aws.provider import SageMakerProvider


class SageMakerClient(Client):
    """A :class:`voyageai.Client` that routes ``embed``, ``contextualized_embed``,
    ``rerank`` and ``multimodal_embed`` to SageMaker endpoints. Model names,
    response objects and errors are the Voyage API's, so this client and the
    regular one are interchangeable.

    Requires ``botocore`` (``pip install "voyageai[aws]"``), loaded on first use.

    All arguments are keyword-only. ``region``, ``endpoint_map``, the AWS
    credentials, ``profile_name`` and ``discovery_cache_ttl_in_seconds`` are the
    :class:`~voyageai.cloud.aws.provider.SageMakerProvider` options; ``api_key``,
    ``max_retries``, ``timeout`` and ``base_url`` are the regular client options.
    With a Voyage API key, a model no endpoint serves falls back to the Voyage
    API with a warning; without one, the resolution error is raised.

    Example::

        client = voyageai.SageMakerClient(region="us-east-1")
        client.embed(["hello world"], model="voyage-3-large")
    """

    def __init__(
        self,
        *,
        region: Optional[str] = None,
        endpoint_map: Optional[Mapping[str, str]] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        profile_name: Optional[str] = None,
        discovery_cache_ttl_in_seconds: Optional[float] = None,
        api_key: Optional[str] = None,
        max_retries: int = 0,
        timeout: Optional[float] = None,
        base_url: Optional[str] = None,
    ) -> None:
        super().__init__(
            api_key,
            max_retries,
            timeout,
            base_url,
            provider=SageMakerProvider(
                region=region,
                endpoint_map=endpoint_map,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,
                profile_name=profile_name,
                discovery_cache_ttl_in_seconds=discovery_cache_ttl_in_seconds,
            ),
        )


class AsyncSageMakerClient(AsyncClient):
    """The async counterpart of :class:`SageMakerClient`; same arguments."""

    def __init__(
        self,
        *,
        region: Optional[str] = None,
        endpoint_map: Optional[Mapping[str, str]] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        profile_name: Optional[str] = None,
        discovery_cache_ttl_in_seconds: Optional[float] = None,
        api_key: Optional[str] = None,
        max_retries: int = 0,
        timeout: Optional[float] = None,
        base_url: Optional[str] = None,
    ) -> None:
        super().__init__(
            api_key,
            max_retries,
            timeout,
            base_url,
            provider=SageMakerProvider(
                region=region,
                endpoint_map=endpoint_map,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,
                profile_name=profile_name,
                discovery_cache_ttl_in_seconds=discovery_cache_ttl_in_seconds,
            ),
        )
