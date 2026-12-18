"""Endpoint resolution. Mirrors the TypeScript ``sagemaker-resolver.test.ts``."""

import math
import threading
import time

import pytest
from voyageai.cloud.aws.product_map import PRODUCT_MAP
from voyageai.cloud.aws.resolver import SageMakerEndpointResolver
from voyageai.cloud.providers import ProviderResolutionError

from tests.cloud.conftest import REGION, FakeDiscovery


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(endpoints, endpoint_map=None, ttl=300, clock=None, discovery=None):
    discovery = discovery or FakeDiscovery(endpoints)
    resolver = SageMakerEndpointResolver(
        region=REGION,
        endpoint_map=endpoint_map or {},
        discovery_cache_ttl_in_seconds=ttl,
        discovery=discovery,
        product_map=PRODUCT_MAP,
        clock=clock or Clock(),
    )
    return resolver, discovery


def test_discovers_the_single_endpoint_serving_the_model():
    resolver, discovery = make(
        {"a": {"model": "voyage-4-lite"}, "b": {"model": "rerank-2.5"}, "c": {}}
    )
    assert resolver.resolve("voyage-4-lite") == "a"
    assert resolver.resolve("rerank-2.5") == "b"


def test_endpoint_map_wins_and_needs_no_aws_call():
    resolver, discovery = make(
        {"a": {"model": "voyage-4-lite"}}, endpoint_map={"voyage-4-lite": "pinned"}
    )
    assert resolver.resolve("voyage-4-lite") == "pinned"
    assert discovery.calls == {"list": 0, "product_id": 0, "tag": 0}


def test_several_matches_are_disambiguated_by_tag_then_name():
    endpoints = {
        "x": {"model": "voyage-4-lite"},
        "y": {"model": "voyage-4-lite", "tag": "Voyage-4-Lite"},
    }
    assert make(endpoints)[0].resolve("voyage-4-lite") == "y"

    named = {"voyage-4-lite": {"model": "voyage-4-lite"}, "z": {"model": "voyage-4-lite"}}
    assert make(named)[0].resolve("voyage-4-lite") == "voyage-4-lite"


def test_ambiguous_match_is_a_resolution_error():
    resolver, _ = make({"x": {"model": "voyage-4-lite"}, "y": {"model": "voyage-4-lite"}})
    with pytest.raises(
        ProviderResolutionError, match=r"Multiple SageMaker endpoints .* \['x', 'y'\]"
    ) as raised:
        resolver.resolve("voyage-4-lite")
    assert raised.value.kind == "invalid_request"


def test_unidentified_endpoints_match_by_tag_or_normalized_name():
    tagged = {"self-built": {"product_id": "prod-private", "tag": "rerank-2.5"}}
    assert make(tagged)[0].resolve("rerank-2.5") == "self-built"
    named = {"rerank-2-5": {}}
    assert make(named)[0].resolve("rerank-2.5") == "rerank-2-5"


def test_endpoints_identified_as_another_model_are_never_picked_by_tag_or_name():
    endpoints = {
        # Identified as voyage-4-large by its ProductId, despite the misleading tag and name.
        "voyage-4-lite": {"model": "voyage-4-large", "tag": "voyage-4-lite"},
    }
    resolver, discovery = make(endpoints)
    with pytest.raises(
        ProviderResolutionError, match="No SageMaker endpoint found for model 'voyage-4-lite'"
    ):
        resolver.resolve("voyage-4-lite")
    assert discovery.calls["tag"] == 0


def test_no_endpoint_error_lists_what_was_checked_and_how_to_fix():
    resolver, _ = make({"b": {"model": "rerank-2.5"}})
    with pytest.raises(ProviderResolutionError) as raised:
        resolver.resolve("voyage-4-large")
    message = str(raised.value)
    assert "region 'us-east-1'" in message
    assert "['b']" in message
    assert "endpoint_map={'voyage-4-large': '<endpoint-name>'}" in message
    assert "voyageai:model=voyage-4-large" in message


def test_found_endpoints_and_resolution_errors_are_cached_until_the_ttl():
    clock = Clock()
    resolver, discovery = make({"a": {"model": "voyage-4-lite"}}, ttl=60, clock=clock)

    assert resolver.resolve("voyage-4-lite") == "a"
    for _ in range(2):
        with pytest.raises(ProviderResolutionError):
            resolver.resolve("voyage-4-large")
    assert resolver.resolve("voyage-4-lite") == "a"
    assert discovery.calls["list"] == 2

    clock.now += 61
    discovery.endpoints["b"] = {"model": "voyage-4-large"}
    assert resolver.resolve("voyage-4-large") == "b"
    assert resolver.resolve("voyage-4-lite") == "a"
    assert discovery.calls["list"] == 4


def test_cached_errors_are_fresh_exceptions():
    resolver, _ = make({})
    errors = []
    for _ in range(2):
        try:
            resolver.resolve("voyage-4-large")
        except ProviderResolutionError as e:
            errors.append(e)
    assert errors[0] is not errors[1]
    assert str(errors[0]) == str(errors[1])


def test_ttl_zero_disables_and_infinity_keeps_forever():
    clock = Clock()
    resolver, discovery = make({"a": {"model": "voyage-4-lite"}}, ttl=0, clock=clock)
    resolver.resolve("voyage-4-lite")
    resolver.resolve("voyage-4-lite")
    assert discovery.calls["list"] == 2

    resolver, discovery = make({"a": {"model": "voyage-4-lite"}}, ttl=math.inf, clock=clock)
    resolver.resolve("voyage-4-lite")
    clock.now += 10**9
    resolver.resolve("voyage-4-lite")
    assert discovery.calls["list"] == 1


def test_transient_errors_are_not_cached():
    class Flaky(FakeDiscovery):
        def list_in_service_endpoint_names(self):
            names = super().list_in_service_endpoint_names()
            if self.calls["list"] == 1:
                raise RuntimeError("ThrottlingException")
            return names

    resolver, discovery = make({}, discovery=Flaky({"a": {"model": "voyage-4-lite"}}))
    with pytest.raises(RuntimeError):
        resolver.resolve("voyage-4-lite")
    assert resolver.resolve("voyage-4-lite") == "a"


def test_concurrent_cold_resolutions_of_one_model_run_discovery_once():
    class Slow(FakeDiscovery):
        def list_in_service_endpoint_names(self):
            time.sleep(0.05)
            return super().list_in_service_endpoint_names()

    resolver, discovery = make({}, discovery=Slow({"a": {"model": "voyage-4-lite"}}))
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(resolver.resolve("voyage-4-lite")))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["a"] * 8
    assert discovery.calls["list"] == 1
