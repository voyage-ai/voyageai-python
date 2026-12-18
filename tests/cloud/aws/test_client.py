"""voyageai.SageMakerClient / AsyncSageMakerClient. Mirrors the TypeScript
``sagemaker-client.test.ts``."""

import asyncio

import pytest
import voyageai
from voyageai.cloud import ProviderResolutionError
from voyageai.cloud.aws.provider import SageMakerProvider

from tests.cloud.conftest import EMBED_RESPONSE


def test_sagemaker_client_routes_to_sagemaker_without_a_key(aws, http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.SageMakerClient(region="us-west-2", max_retries=2, timeout=30)

    assert isinstance(client, voyageai.Client)
    assert isinstance(client.provider, SageMakerProvider)
    result = client.embed(["hi"], model="voyage-4-lite")

    assert result.embeddings == [[0.5, 0.25]]
    assert http.requests[0].url.startswith("https://runtime.sagemaker.us-west-2.amazonaws.com/")
    assert client.max_retries == 2


def test_async_sagemaker_client(aws, http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.AsyncSageMakerClient(
        region="us-west-2", endpoint_map={"voyage-4-lite": "pinned"}
    )

    assert isinstance(client, voyageai.AsyncClient)
    asyncio.run(client.embed(["hi"], model="voyage-4-lite"))

    assert http.requests[0].url.endswith("/endpoints/pinned/invocations")
    assert aws.discovery.calls["list"] == 0


def test_arguments_are_keyword_only_and_validated_at_construction():
    with pytest.raises(TypeError):
        voyageai.SageMakerClient("us-east-1")
    with pytest.raises(ValueError, match="must be provided together"):
        voyageai.SageMakerClient(region="us-east-1", aws_access_key_id="AKID")


def test_explicit_provider_with_a_key_falls_back_with_a_warning(aws, http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.SageMakerClient(region="us-east-1", api_key="pa-key")

    with pytest.warns(UserWarning, match="could not be routed to provider 'aws'"):
        client.embed(["hi"], model="voyage-4-large")

    assert http.requests[0].url == "https://api.voyageai.com/v1/embeddings"


def test_explicit_provider_without_a_key_raises(aws, http):
    client = voyageai.SageMakerClient(region="us-east-1")
    with pytest.raises(ProviderResolutionError):
        client.embed(["hi"], model="voyage-4-large")
    assert http.requests == []


def test_no_secret_in_a_used_client(aws, http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.SageMakerClient(
        region="us-east-1",
        aws_access_key_id="AKIDSECRETID",
        aws_secret_access_key="TOPSECRETKEY",
        aws_session_token="SESSIONTOKEN",
    )
    client.embed(["hi"], model="voyage-4-lite")

    text = repr(client) + repr(client.provider) + repr(vars(client)) + repr(vars(client.provider))
    for secret in ("AKIDSECRETID", "TOPSECRETKEY", "SESSIONTOKEN"):
        assert secret not in text


def test_exported_from_the_package():
    from voyageai.cloud import AsyncSageMakerClient, SageMakerClient

    assert SageMakerClient is voyageai.SageMakerClient
    assert AsyncSageMakerClient is voyageai.AsyncSageMakerClient
