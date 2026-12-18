"""SageMaker option parsing. Mirrors the TypeScript ``sagemaker-config.test.ts``."""

import math

import pytest
from voyageai.cloud.aws.config import (
    DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS,
    DefaultCredentials,
    ProfileCredentials,
    StaticCredentials,
    normalize_name,
    parse_sagemaker_options,
)


def test_defaults():
    config = parse_sagemaker_options({})
    assert config.region is None
    assert config.endpoint_map == {}
    assert config.credentials == DefaultCredentials()
    assert config.discovery_cache_ttl_in_seconds == DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS == 300


@pytest.mark.parametrize(
    "option,env,expected",
    [
        ("us-west-2", {"AWS_REGION": "eu-west-1"}, "us-west-2"),
        (None, {"AWS_REGION": "eu-west-1", "AWS_DEFAULT_REGION": "ap-south-1"}, "eu-west-1"),
        (None, {"AWS_DEFAULT_REGION": "ap-south-1"}, "ap-south-1"),
        (None, {}, None),
    ],
)
def test_region_sources_in_order(option, env, expected):
    assert parse_sagemaker_options(env, region=option).region == expected


@pytest.mark.parametrize(
    "option,env,name",
    [
        ("", {"AWS_REGION": "eu-west-1"}, "The `region` option"),
        (None, {"AWS_REGION": " ", "AWS_DEFAULT_REGION": "eu-west-1"}, "AWS_REGION"),
        (None, {"AWS_DEFAULT_REGION": ""}, "AWS_DEFAULT_REGION"),
    ],
)
def test_a_region_set_but_empty_is_an_error_not_a_reason_to_try_the_next(option, env, name):
    with pytest.raises(ValueError, match=f"{name} is set but empty"):
        parse_sagemaker_options(env, region=option)


def test_static_credentials_and_profile():
    static = parse_sagemaker_options(
        {}, aws_access_key_id="AKID", aws_secret_access_key="SECRET", aws_session_token="TOKEN"
    ).credentials
    assert static == StaticCredentials("AKID", "SECRET", "TOKEN")
    assert parse_sagemaker_options({}, profile_name="dev").credentials == ProfileCredentials("dev")


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"aws_access_key_id": "AKID"}, "must be provided together"),
        ({"aws_secret_access_key": "SECRET"}, "must be provided together"),
        ({"aws_session_token": "TOKEN"}, "only valid together with the key pair"),
        (
            {"profile_name": "dev", "aws_access_key_id": "A", "aws_secret_access_key": "S"},
            "mutually exclusive",
        ),
        ({"endpoint_map": ["voyage-4"]}, "endpoint_map must map"),
        ({"endpoint_map": {"voyage-4": ""}}, "endpoint_map must map"),
        ({"discovery_cache_ttl_in_seconds": -1}, "0 or more"),
        ({"discovery_cache_ttl_in_seconds": math.nan}, "0 or more"),
        ({"discovery_cache_ttl_in_seconds": "60"}, "0 or more"),
        ({"discovery_cache_ttl_in_seconds": True}, "0 or more"),
    ],
)
def test_invalid_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        parse_sagemaker_options({}, **kwargs)


@pytest.mark.parametrize("ttl", [0, 1.5, math.inf])
def test_cache_ttl_values(ttl):
    assert (
        parse_sagemaker_options(
            {}, discovery_cache_ttl_in_seconds=ttl
        ).discovery_cache_ttl_in_seconds
        == ttl
    )


def test_secrets_stay_out_of_repr():
    config = parse_sagemaker_options(
        {},
        region="us-east-1",
        aws_access_key_id="AKIDSECRETID",
        aws_secret_access_key="TOPSECRETKEY",
        aws_session_token="SESSIONTOKEN",
    )
    for text in (repr(config), str(config), repr(config.credentials)):
        for secret in ("AKIDSECRETID", "TOPSECRETKEY", "SESSIONTOKEN"):
            assert secret not in text


def test_normalize_name():
    assert normalize_name("Rerank-2.5") == "rerank-2-5"
