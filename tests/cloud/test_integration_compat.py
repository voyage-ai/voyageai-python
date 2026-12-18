"""Integrations that build their own client reach SageMaker through
VOYAGE_CLOUD_PROVIDER alone. Mirrors the TypeScript ``integration-compat.test.ts``.

The client construction below is a faithful copy of what the integrations do
(``langchain-voyageai``'s ``VoyageAIEmbeddings.validate_environment`` and
LlamaIndex's ``VoyageEmbedding.__init__``); nothing in them knows about
providers. AWS is a fake account with two Marketplace endpoints.
"""

import asyncio
import warnings

import pytest
import voyageai
from voyageai.cloud import ProviderResolutionError

from tests.cloud.conftest import EMBED_RESPONSE, RERANK_RESPONSE


def langchain_clients(voyage_api_key, max_retries=0, timeout=None, base_url=None):
    """langchain-voyageai: VoyageAIEmbeddings / VoyageAIRerank."""
    client = voyageai.Client(
        api_key=voyage_api_key,
        max_retries=max_retries,
        timeout=timeout,
        base_url=base_url,
    )
    aclient = voyageai.AsyncClient(
        api_key=voyage_api_key,
        max_retries=max_retries,
        timeout=timeout,
        base_url=base_url,
    )
    client.append_client_metadata(name="langchain", version="0.3.0")
    return client, aclient


def llama_index_client(voyage_api_key=None):
    """llama-index-embeddings-voyageai: VoyageEmbedding."""
    return voyageai.Client(api_key=voyage_api_key)


@pytest.fixture
def sagemaker_env(monkeypatch, aws):
    monkeypatch.setenv("VOYAGE_CLOUD_PROVIDER", "aws")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    return aws


def test_langchain_embeddings_hit_sagemaker_signed_without_the_voyage_key(sagemaker_env, http):
    http.respond(200, EMBED_RESPONSE)
    # langchain requires voyage_api_key; SageMaker-only users put a placeholder there.
    client, aclient = langchain_clients("placeholder-key")

    result = client.embed(["hello"], model="voyage-4-lite", input_type="document")
    aresult = asyncio.run(aclient.embed(["hello"], model="voyage-4-lite", input_type="query"))

    assert result.embeddings == [[0.5, 0.25]] == aresult.embeddings
    assert len(http.requests) == 2
    for sent in http.requests:
        assert (
            sent.url
            == "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/voyage-4-lite-ep/invocations"
        )
        assert sent.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert "X-Amz-Date" in sent.headers
        assert "placeholder-key" not in repr(sent.headers)
    signed = sagemaker_env.signer.calls[0]["headers"]
    assert signed["X-Voyage-Model"] == "voyage-4-lite"
    assert signed["X-Voyage-Wrapper"] == "langchain/0.3.0"
    assert signed["Accept"] == "application/json"
    assert "Authorization" not in signed


def test_llama_index_keyless_rerank_hits_sagemaker(sagemaker_env, http):
    http.respond(200, RERANK_RESPONSE)
    client = llama_index_client()

    result = client.rerank("q", ["a", "b"], model="rerank-2.5", top_k=1)

    assert result.results[0].document == "b"
    assert http.requests[0].url.endswith("/endpoints/rerank-ep/invocations")


def test_discovery_runs_once_per_process_not_per_request_or_client(sagemaker_env, http):
    http.respond(200, EMBED_RESPONSE)

    for _ in range(5):
        # Integrations may build a client per call.
        langchain_clients("placeholder-key")[0].embed(["x"], model="voyage-4-lite")

    assert sagemaker_env.loads == 1
    assert sagemaker_env.discovery.calls["list"] == 1
    assert len(http.requests) == 5


def test_valid_key_and_no_endpoint_raises_without_http_or_warning(sagemaker_env, http):
    client, aclient = langchain_clients("pa-a-real-voyage-key")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ProviderResolutionError, match="No SageMaker endpoint found"):
            client.embed(["secret input"], model="voyage-4-large")
        with pytest.raises(ProviderResolutionError, match="No SageMaker endpoint found"):
            asyncio.run(aclient.embed(["secret input"], model="voyage-4-large"))

    assert http.requests == []
    # The failed resolution is cached too: no re-discovery on the second call.
    assert sagemaker_env.discovery.calls["list"] == 1


def test_discovery_permission_denied_never_falls_back(sagemaker_env, http):
    sagemaker_env.discovery.deny = True
    client, _ = langchain_clients("pa-a-real-voyage-key")

    with pytest.raises(ProviderResolutionError) as raised:
        client.embed(["secret input"], model="voyage-4-lite")
    assert raised.value.kind == "authentication"
    assert http.requests == []
