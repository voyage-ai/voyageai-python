"""VOYAGE_CLOUD_PROVIDER selection. Mirrors the TypeScript ``env-provider.test.ts``."""

import threading

import pytest
import voyageai
from voyageai.cloud import PROVIDER_ENV_VAR, environment_provider, provider_from_env
from voyageai.cloud.aws.provider import SageMakerProvider

from tests.cloud.conftest import FakeProvider


@pytest.mark.parametrize("value", [None, "", "  ", "voyage"])
def test_unset_empty_or_voyage_means_the_voyage_api(value):
    env = {} if value is None else {PROVIDER_ENV_VAR: value}
    assert provider_from_env(env) is None


def test_aws_builds_a_sagemaker_provider_from_the_aws_environment():
    provider = provider_from_env({PROVIDER_ENV_VAR: " aws ", "AWS_REGION": "eu-west-1"})
    assert isinstance(provider, SageMakerProvider)
    assert provider.name == "aws"
    assert "eu-west-1" in repr(provider)


@pytest.mark.parametrize("alias", ["azure", "gcp"])
def test_reserved_aliases_fail_at_construction(alias, monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, alias)
    with pytest.raises(ValueError, match=f"'{alias}' provider is reserved"):
        voyageai.Client()


@pytest.mark.parametrize("alias", ["AWS", "sagemaker", "openai"])
def test_unknown_values_fail_at_construction_and_list_the_choices(alias, monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, alias)
    with pytest.raises(ValueError, match="unknown provider. Use one of: voyage, aws."):
        voyageai.AsyncClient()


def test_empty_region_fails_at_construction(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "aws")
    monkeypatch.setenv("AWS_REGION", "")
    with pytest.raises(ValueError, match="AWS_REGION is set but empty"):
        voyageai.Client()


def test_aws_without_region_constructs_and_defers_the_profile_lookup(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "aws")
    client = voyageai.Client()
    assert isinstance(client.provider, SageMakerProvider)


def test_no_environment_provider_by_default():
    assert voyageai.Client(api_key="pa-key").provider is None
    assert environment_provider({}) is None


def test_clients_built_from_the_same_settings_share_one_provider(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "aws")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    first = voyageai.Client()
    second = voyageai.AsyncClient(api_key="pa-key")
    assert first.provider is second.provider

    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert voyageai.Client().provider is not first.provider

    monkeypatch.setenv("AWS_REGION", "us-east-1")
    assert voyageai.Client().provider is first.provider

    monkeypatch.setenv("AWS_PROFILE", "other")
    assert voyageai.Client().provider is not first.provider


def test_concurrent_construction_builds_one_provider(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "aws")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    providers = []
    barrier = threading.Barrier(8)

    def build():
        barrier.wait()
        providers.append(voyageai.Client().provider)

    threads = [threading.Thread(target=build) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(p) for p in providers}) == 1


def test_a_failed_build_is_not_remembered(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "aws")
    monkeypatch.setenv("AWS_REGION", " ")
    with pytest.raises(ValueError):
        voyageai.Client()
    with pytest.raises(ValueError):
        voyageai.Client()


def test_explicit_provider_wins_and_the_environment_is_not_read(monkeypatch):
    monkeypatch.setenv(PROVIDER_ENV_VAR, "gcp")  # would raise if it were read
    explicit = FakeProvider()
    assert voyageai.Client(provider=explicit).provider is explicit


def test_the_positional_signature_is_unchanged():
    client = voyageai.Client("pa-key", 3, 12.5, "https://example.test/v1")
    assert client.api_key == "pa-key"
    assert client.max_retries == 3
    assert client._params["request_timeout"] == 12.5
    assert client._params["base_url"] == "https://example.test/v1"
    with pytest.raises(TypeError):
        voyageai.Client("pa-key", 3, 12.5, "https://example.test/v1", FakeProvider())
