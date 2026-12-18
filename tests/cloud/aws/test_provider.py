"""SageMakerProvider. Mirrors the TypeScript ``sagemaker-provider.test.ts``."""

import threading
import time

import pytest
from voyageai.cloud import ProviderResolutionError, Transport
from voyageai.cloud.aws.config import MISSING_REGION_MESSAGE, ProfileCredentials
from voyageai.cloud.aws.provider import SageMakerProvider

from tests.cloud.conftest import FakeAwsDeps, FakeDiscovery


def make(deps=None, env=None, **options):
    deps = deps or FakeAwsDeps(FakeDiscovery({"ep-lite": {"model": "voyage-4-lite"}}))
    loads = []

    def loader():
        loads.append(1)
        return deps

    provider = SageMakerProvider(
        _env={"AWS_REGION": "us-east-1"} if env is None else env, _deps_loader=loader, **options
    )
    return provider, deps, loads


def test_resolve_builds_the_sagemaker_transport():
    provider, deps, _ = make()

    transport = provider.resolve("voyage-4-lite")

    assert isinstance(transport, Transport)
    assert (
        transport.base_url == "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/ep-lite"
    )
    assert transport.path == "/invocations"
    headers = transport.auth.build_headers(
        "post", "https://x/invocations", b"{}", {"X-Voyage-Model": "m"}
    )
    assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
    assert deps.signer.calls[0]["headers"] == {"X-Voyage-Model": "m", "Accept": "application/json"}
    assert transport.response_handler(503, {}, {}).status == 503


def test_construction_never_loads_aws():
    _, _, loads = make()
    assert loads == []


def test_one_deps_resolver_and_signer_per_provider_even_under_concurrency():
    class Slow(FakeDiscovery):
        def list_in_service_endpoint_names(self):
            time.sleep(0.05)
            return super().list_in_service_endpoint_names()

    deps = FakeAwsDeps(Slow({"ep-lite": {"model": "voyage-4-lite"}}))
    provider, _, loads = make(deps)
    transports = []
    threads = [
        threading.Thread(target=lambda: transports.append(provider.resolve("voyage-4-lite")))
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(transports) == 6
    assert loads == [1]
    assert len(deps.configs) == 2  # one signer, one discovery
    assert deps.discovery.calls["list"] == 1
    assert len({id(t.auth) for t in transports}) == 1


def test_never_declines_a_model():
    provider, _, _ = make()
    with pytest.raises(ProviderResolutionError):
        provider.resolve("voyage-4-large")


def test_region_comes_from_the_profile_when_none_is_configured():
    deps = FakeAwsDeps(
        FakeDiscovery({"ep-lite": {"model": "voyage-4-lite"}}), profile_region="eu-central-1"
    )
    provider, _, _ = make(deps, env={}, profile_name="dev")

    transport = provider.resolve("voyage-4-lite")

    assert "runtime.sagemaker.eu-central-1." in transport.base_url
    assert deps.configs[0].region == "eu-central-1"
    assert deps.configs[0].credentials == ProfileCredentials("dev")


@pytest.mark.parametrize("profile_region", [None, "  ", RuntimeError("ProfileNotFound")])
def test_a_region_found_nowhere_is_a_plain_error_and_not_remembered(profile_region):
    deps = FakeAwsDeps(
        FakeDiscovery({"ep-lite": {"model": "voyage-4-lite"}}), profile_region=profile_region
    )
    provider, _, _ = make(deps, env={})

    with pytest.raises(ValueError, match="SageMaker requires a region") as raised:
        provider.resolve("voyage-4-lite")
    assert not isinstance(raised.value, ProviderResolutionError)
    assert str(raised.value) == MISSING_REGION_MESSAGE

    deps.profile_region = "us-west-2"  # the profile got fixed
    assert "us-west-2" in provider.resolve("voyage-4-lite").base_url


def test_missing_botocore_raises_the_curated_error_on_first_resolve():
    def loader():
        raise ImportError('The package `botocore` is required ... pip install "voyageai[aws]"')

    provider = SageMakerProvider(_env={"AWS_REGION": "us-east-1"}, _deps_loader=loader)
    with pytest.raises(ImportError, match=r"voyageai\[aws\]"):
        provider.resolve("voyage-4-lite")


def test_credentials_stay_out_of_repr_and_the_public_surface():
    provider, _, _ = make(
        aws_access_key_id="AKIDSECRETID",
        aws_secret_access_key="TOPSECRETKEY",
        aws_session_token="SESSIONTOKEN",
    )
    provider.resolve("voyage-4-lite")

    assert not hasattr(provider, "config")
    text = repr(provider) + str(provider) + repr(vars(provider))
    for secret in ("AKIDSECRETID", "TOPSECRETKEY", "SESSIONTOKEN"):
        assert secret not in text
