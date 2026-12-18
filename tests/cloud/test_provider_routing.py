"""Routing through the real APIRequestor with a fake transport (sync and async).

Mirrors the TypeScript SDK's ``provider-routing.test.ts``.
"""

import asyncio
import time
import warnings

import pytest
import tenacity
import voyageai
from voyageai import error
from voyageai.cloud import Operation, ProviderResolutionError, Transport, VoyageApiResponse
from voyageai.cloud.deadline import RESOLUTION_TIMEOUT_MESSAGE

from tests.cloud.conftest import (
    CONTEXTUALIZED_RESPONSE,
    EMBED_RESPONSE,
    MULTIMODAL_INPUTS,
    MULTIMODAL_RESPONSE,
    RERANK_RESPONSE,
    FakeProvider,
    b64_floats,
    identity_handler,
)

MODES = ["sync", "async"]


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr("voyageai.client.wait_exponential_jitter", lambda **_: tenacity.wait_none())
    monkeypatch.setattr(
        "voyageai.client_async.wait_exponential_jitter", lambda **_: tenacity.wait_none()
    )


def make_client(mode, **kwargs):
    return (voyageai.Client if mode == "sync" else voyageai.AsyncClient)(**kwargs)


def call(mode, client, method, *args, **kwargs):
    result = getattr(client, method)(*args, **kwargs)
    return asyncio.run(result) if mode == "async" else result


@pytest.fixture(params=MODES)
def mode(request):
    return request.param


# ---------------------------------------------------------------------------
# Provider calls
# ---------------------------------------------------------------------------


def test_embed_goes_to_the_transport_signed_and_without_voyage_key(mode, http):
    http.respond(200, EMBED_RESPONSE)
    provider = FakeProvider(serves={"voyage-4-lite"}, handler=identity_handler)
    client = make_client(mode, provider=provider)  # keyless

    result = call(mode, client, "embed", ["hello"], model="voyage-4-lite", input_type="query")

    assert result.embeddings == [[0.5, 0.25]]
    assert result.total_tokens == 3
    (sent,) = http.requests
    assert sent.method == "post"
    assert sent.url == "https://backend.example/endpoints/e1/invocations"
    assert sent.headers["Authorization"] == "FAKE-SIG 1"
    assert sent.headers["X-Voyage-Model"] == "voyage-4-lite"
    assert sent.headers["User-Agent"].startswith("voyageai-python/")
    assert sent.json == {
        "input": ["hello"],
        "model": "voyage-4-lite",
        "input_type": "query",
        "truncation": True,
        "output_dtype": None,
        "output_dimension": None,
        "encoding_format": "base64",
    }
    # The signer saw exactly what was sent, and no Voyage bearer token.
    (signed,) = provider.auth.calls
    assert signed["data"] == sent.data
    assert signed["url"] == sent.url
    assert "Authorization" not in signed["headers"]


def test_base64_embeddings_from_the_provider_are_decoded(mode, http):
    body = {
        **EMBED_RESPONSE,
        "data": [{"object": "embedding", "embedding": b64_floats([1.5, -2.0]), "index": 0}],
    }
    http.respond(200, body)
    client = make_client(mode, provider=FakeProvider(serves={"voyage-4-lite"}))

    result = call(mode, client, "embed", ["hello"], model="voyage-4-lite")

    assert result.embeddings == [[1.5, -2.0]]


def test_voyage_api_key_never_reaches_the_provider(mode, http):
    http.respond(200, EMBED_RESPONSE)
    provider = FakeProvider(serves={"voyage-4-lite"})
    client = make_client(mode, api_key="pa-very-secret", provider=provider)

    call(mode, client, "embed", ["hello"], model="voyage-4-lite")

    (sent,) = http.requests
    assert "pa-very-secret" not in repr(sent.headers)
    assert "pa-very-secret" not in repr(provider.auth.calls)


@pytest.mark.parametrize(
    "method,args,kwargs,response,check",
    [
        (
            "rerank",
            ("query", ["a", "b"]),
            {"model": "rerank-2.5"},
            RERANK_RESPONSE,
            lambda r: [x.document for x in r.results] == ["b", "a"],
        ),
        (
            "contextualized_embed",
            ([["one", "two"]],),
            {"model": "voyage-context-4", "input_type": "document"},
            CONTEXTUALIZED_RESPONSE,
            lambda r: r.results[0].embeddings == [[0.1], [0.2]],
        ),
        (
            "multimodal_embed",
            (MULTIMODAL_INPUTS,),
            {"model": "voyage-multimodal-3.5"},
            MULTIMODAL_RESPONSE,
            lambda r: r.embeddings == [[0.5, 0.6]] and r.text_tokens == 1,
        ),
    ],
)
def test_every_operation_is_routed(mode, http, method, args, kwargs, response, check):
    http.respond(200, response)
    provider = FakeProvider(serves={kwargs["model"]})
    client = make_client(mode, provider=provider)

    result = call(mode, client, method, *args, **kwargs)

    assert check(result)
    (sent,) = http.requests
    assert sent.url.endswith("/invocations")
    assert sent.json["model"] == kwargs["model"]
    assert sent.headers["X-Voyage-Model"] == kwargs["model"]


def test_paths_and_request_adapter(mode, http):
    http.respond(200, RERANK_RESPONSE)
    seen = []

    def adapter(operation, body):
        seen.append(operation)
        return {**body, "adapted": True}

    class PathProvider(FakeProvider):
        def resolve(self, model):
            return Transport(
                base_url="https://backend.example/v2/",
                auth=self.auth,
                paths={Operation.RERANK: "score"},
                request_adapter=adapter,
            )

    client = make_client(mode, provider=PathProvider())
    call(mode, client, "rerank", "q", ["a", "b"], model="rerank-2.5")

    (sent,) = http.requests
    assert sent.url == "https://backend.example/v2/score"
    assert sent.json["adapted"] is True
    assert seen == [Operation.RERANK]


def test_without_a_transport_path_the_operation_path_is_kept(mode, http):
    http.respond(200, EMBED_RESPONSE)

    class PlainProvider(FakeProvider):
        def resolve(self, model):
            return Transport(base_url="https://proxy.example/v1", auth=self.auth)

    client = make_client(mode, provider=PlainProvider())
    call(mode, client, "embed", ["x"], model="voyage-4-lite")

    assert http.requests[0].url == "https://proxy.example/v1/embeddings"


# ---------------------------------------------------------------------------
# Declines and fallback
# ---------------------------------------------------------------------------


def test_declined_model_goes_to_the_voyage_api_with_the_key(mode, http):
    http.respond(200, EMBED_RESPONSE)
    provider = FakeProvider(declines={"voyage-4-large"})
    client = make_client(mode, api_key="pa-key", provider=provider)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # declining is silent
        call(mode, client, "embed", ["x"], model="voyage-4-large")

    (sent,) = http.requests
    assert sent.url == "https://api.voyageai.com/v1/embeddings"
    assert sent.headers["Authorization"] == "Bearer pa-key"
    assert provider.auth.calls == []


def test_declined_model_without_key_fails_before_sending(mode, http):
    client = make_client(mode, provider=FakeProvider(declines={"voyage-4-large"}))

    with pytest.raises(error.AuthenticationError, match="API key is required"):
        call(mode, client, "embed", ["x"], model="voyage-4-large")
    assert http.requests == []


def test_explicit_provider_falls_back_with_a_key_and_warns_once_per_model(mode, http):
    http.respond(200, EMBED_RESPONSE)
    provider = FakeProvider(error=ProviderResolutionError("no endpoint for it"))
    client = make_client(mode, api_key="pa-key", provider=provider)

    with pytest.warns(UserWarning) as record:
        call(mode, client, "embed", ["x"], model="voyage-4-large")
        call(mode, client, "embed", ["x"], model="voyage-4-large")
        call(mode, client, "embed", ["x"], model="voyage-3.5")

    messages = [str(w.message) for w in record if "falling back" in str(w.message)]
    assert messages == [
        "Model 'voyage-4-large' could not be routed to provider 'fake' (no endpoint for it); "
        "falling back to the Voyage API.",
        "Model 'voyage-3.5' could not be routed to provider 'fake' (no endpoint for it); "
        "falling back to the Voyage API.",
    ]
    assert [r.url for r in http.requests] == ["https://api.voyageai.com/v1/embeddings"] * 3
    assert all(r.headers["Authorization"] == "Bearer pa-key" for r in http.requests)


def test_explicit_provider_without_key_reraises(mode, http):
    client = make_client(mode, provider=FakeProvider(error=ProviderResolutionError("nope")))

    with pytest.raises(ProviderResolutionError, match="nope"):
        call(mode, client, "embed", ["x"], model="voyage-4-large")
    assert http.requests == []


def test_environment_provider_never_falls_back(mode, http, monkeypatch):
    provider = FakeProvider(error=ProviderResolutionError("no endpoint", "invalid_request"))
    monkeypatch.setattr("voyageai._base.environment_provider", lambda: provider)
    client = make_client(mode, api_key="pa-key")
    assert client.provider is provider

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ProviderResolutionError, match="no endpoint"):
            call(mode, client, "embed", ["x"], model="voyage-4-large")
    assert http.requests == []


def test_explicit_provider_wins_over_the_environment(mode, monkeypatch):
    env = FakeProvider()
    explicit = FakeProvider()
    monkeypatch.setattr("voyageai._base.environment_provider", lambda: env)
    assert make_client(mode, provider=explicit).provider is explicit


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("botocore exploded"),
        ImportError('pip install "voyageai[aws]"'),
        error.InvalidRequestError("a real 400"),
        error.AuthenticationError("a real 401"),
    ],
)
def test_other_resolution_errors_never_fall_back(mode, http, exc):
    client = make_client(mode, api_key="pa-key", provider=FakeProvider(error=exc))

    with pytest.raises(type(exc)):
        call(mode, client, "embed", ["x"], model="voyage-4-large")
    assert http.requests == []


def test_local_models_never_reach_the_provider():
    provider = FakeProvider()
    client = voyageai.Client(provider=provider)
    assert client._route("voyage-4-nano") is None
    assert provider.resolved == []


# ---------------------------------------------------------------------------
# Response translation, retries
# ---------------------------------------------------------------------------


def test_translated_429_is_retried_and_every_attempt_is_signed_afresh(mode, http):
    def handler(status, body, headers):
        if status == 200:
            return VoyageApiResponse(200, body)
        return VoyageApiResponse(429, {"detail": "throttled"})

    http.respond(400, {"backend": "throttle"}).respond(200, EMBED_RESPONSE)
    provider = FakeProvider(serves={"voyage-4-lite"}, handler=handler)
    client = make_client(mode, provider=provider, max_retries=3)

    result = call(mode, client, "embed", ["x"], model="voyage-4-lite")

    assert result.embeddings == [[0.5, 0.25]]
    assert len(http.requests) == 2
    assert [r.headers["X-Amz-Date"] for r in http.requests] == ["attempt-1", "attempt-2"]
    assert provider.resolved == ["voyage-4-lite"]  # resolution runs once, outside the retries


def test_translated_503_is_retried_and_its_detail_kept(mode, http):
    def handler(status, body, headers):
        return VoyageApiResponse(503, {"detail": "model not ready (endpoint 'e1')"})

    http.respond(500, {"x": 1})
    client = make_client(
        mode, provider=FakeProvider(serves={"voyage-4-lite"}, handler=handler), max_retries=2
    )

    with pytest.raises(error.ServiceUnavailableError, match="model not ready"):
        call(mode, client, "embed", ["x"], model="voyage-4-lite")
    assert len(http.requests) == 2


def test_translated_400_raises_invalid_request_without_retry(mode, http):
    def handler(status, body, headers):
        return VoyageApiResponse(400, {"detail": "bad input (endpoint 'e1')"})

    http.respond(424, "container said no")
    client = make_client(
        mode, provider=FakeProvider(serves={"voyage-4-lite"}, handler=handler), max_retries=3
    )

    with pytest.raises(error.InvalidRequestError, match="bad input"):
        call(mode, client, "embed", ["x"], model="voyage-4-lite")
    assert len(http.requests) == 1


def test_status_outside_the_http_range_becomes_502(mode, http):
    def handler(status, body, headers):
        return VoyageApiResponse(999, {"detail": "weird"})

    http.respond(200, EMBED_RESPONSE)
    client = make_client(mode, provider=FakeProvider(serves={"voyage-4-lite"}, handler=handler))

    with pytest.raises(error.ServiceUnavailableError) as raised:
        call(mode, client, "embed", ["x"], model="voyage-4-lite")
    assert raised.value.http_status == 502


def test_handler_receives_parsed_json_text_and_empty_bodies(mode, http):
    seen = []

    def handler(status, body, headers):
        seen.append(body)
        return VoyageApiResponse(200, EMBED_RESPONSE)

    http.respond(200, {"a": 1}).respond(200, "plain text", {"Content-Type": "text/plain"}).respond(
        200, None
    )
    client = make_client(mode, provider=FakeProvider(serves={"voyage-4-lite"}, handler=handler))
    for _ in range(3):
        call(mode, client, "embed", ["x"], model="voyage-4-lite")

    assert seen == [{"a": 1}, "plain text", None]


# ---------------------------------------------------------------------------
# Timeout budget
# ---------------------------------------------------------------------------


class SlowProvider(FakeProvider):
    def __init__(self, delay, **kwargs):
        super().__init__(**kwargs)
        self.delay = delay

    def resolve(self, model):
        time.sleep(self.delay)
        return super().resolve(model)


def test_resolution_beyond_the_timeout_raises_timeout(mode, http):
    client = make_client(mode, provider=SlowProvider(0.5, serves={"voyage-4-lite"}), timeout=0.1)

    def attempt():
        started = time.monotonic()
        with pytest.raises(error.Timeout, match=RESOLUTION_TIMEOUT_MESSAGE):
            client.embed(["x"], model="voyage-4-lite")
        return time.monotonic() - started

    async def aattempt():
        started = time.monotonic()
        with pytest.raises(error.Timeout, match=RESOLUTION_TIMEOUT_MESSAGE):
            await client.embed(["x"], model="voyage-4-lite")
        return time.monotonic() - started

    # The caller stops waiting at the deadline; the resolution finishes in the
    # background (asyncio.run itself waits for it when closing the loop).
    elapsed = attempt() if mode == "sync" else asyncio.run(aattempt())
    assert elapsed < 0.45
    assert http.requests == []


def test_resolution_consumes_the_request_timeout_budget(mode, http):
    http.respond(200, EMBED_RESPONSE)
    client = make_client(mode, provider=SlowProvider(0.2, serves={"voyage-4-lite"}), timeout=5)

    call(mode, client, "embed", ["x"], model="voyage-4-lite")

    (sent,) = http.requests
    if mode == "sync":
        budget = sent.timeout
    else:
        budget = sent.timeout.total
    assert 4.0 < budget <= 4.81


def test_no_timeout_means_no_budget(mode, http):
    http.respond(200, EMBED_RESPONSE)
    client = make_client(mode, provider=SlowProvider(0.05, serves={"voyage-4-lite"}))

    call(mode, client, "embed", ["x"], model="voyage-4-lite")

    assert len(http.requests) == 1


def test_without_provider_the_request_timeout_is_untouched(mode, http):
    http.respond(200, EMBED_RESPONSE)
    client = make_client(mode, api_key="pa-key", timeout=7)

    call(mode, client, "embed", ["x"], model="voyage-4-large")

    sent = http.requests[0]
    assert (sent.timeout if mode == "sync" else sent.timeout.total) == 7
    assert client._prepare_call("voyage-4-large") is client._params
