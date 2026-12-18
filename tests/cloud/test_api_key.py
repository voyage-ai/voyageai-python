"""API key handling with providers. Mirrors the TypeScript ``api-key.test.ts``."""

import pytest
import voyageai
from voyageai import error

from tests.cloud.conftest import EMBED_RESPONSE, FakeProvider


@pytest.mark.parametrize("arg,env", [("", None), (None, ""), ("", "")])
def test_an_empty_key_counts_as_no_key(monkeypatch, http, arg, env):
    if env is not None:
        monkeypatch.setenv("VOYAGE_API_KEY", env)
    client = voyageai.Client(api_key=arg)
    assert not client.api_key

    with pytest.raises(error.AuthenticationError, match="API key is required"):
        client.embed(["x"], model="voyage-4-large")
    assert http.requests == []


def test_keyless_provider_call_needs_no_key(http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.Client(provider=FakeProvider(serves={"voyage-4-lite"}))

    client.embed(["x"], model="voyage-4-lite")

    assert http.requests[0].headers["Authorization"] == "FAKE-SIG 1"


def test_keyless_provider_call_fails_before_validation_when_declined(http):
    client = voyageai.Client(provider=FakeProvider(declines={"voyage-context-4"}))
    # Invalid inputs: the missing key is reported first, before validation.
    with pytest.raises(error.AuthenticationError):
        client.contextualized_embed(inputs="not a list", model="voyage-context-4")
    assert http.requests == []


def test_key_from_the_environment_is_used_for_the_api(monkeypatch, http):
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-env")
    http.respond(200, EMBED_RESPONSE)
    voyageai.Client(provider=FakeProvider(declines={"voyage-4-large"})).embed(
        ["x"], model="voyage-4-large"
    )
    assert http.requests[0].headers["Authorization"] == "Bearer pa-env"
