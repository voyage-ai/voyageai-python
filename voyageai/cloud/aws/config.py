"""AWS SageMaker configuration parsing and validation.

Pure Python: this module never imports ``botocore``. The provider options are
parsed exactly once, when the provider is built, into a frozen
:class:`SageMakerConfig`; option errors are raised there, never at first call.

The region comes from the ``region`` option, else ``AWS_REGION`` /
``AWS_DEFAULT_REGION``. One that is set but empty is an error at construction.
When none is set, the region of the AWS profile (``profile_name``, else
``AWS_PROFILE``, else ``default``) is read on the first SageMaker request; a
region found nowhere fails that request. Credential *resolution* (finding the
actual keys) is likewise deferred to the first request.

Kept in lockstep with the TypeScript SDK's ``src/cloud/aws/config.ts``.
"""

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Union

#: Default of ``discovery_cache_ttl_in_seconds``: five minutes.
DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS = 300

#: Error message for a region found neither in the options, the environment
#: nor the AWS profile.
MISSING_REGION_MESSAGE = (
    "SageMaker requires a region. Set `region` in the SageMaker options, the AWS_REGION / "
    "AWS_DEFAULT_REGION environment variable, or `region` in the AWS profile (~/.aws/config)."
)


@dataclass(frozen=True)
class StaticCredentials:
    """Explicit AWS keys. Secrets are kept out of ``repr``."""

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: Optional[str] = field(default=None, repr=False)


@dataclass(frozen=True)
class ProfileCredentials:
    """Credentials of a named AWS profile."""

    profile_name: str


@dataclass(frozen=True)
class DefaultCredentials:
    """The botocore default credential chain (environment, shared files, IMDS/IRSA/SSO)."""


CredentialSource = Union[StaticCredentials, ProfileCredentials, DefaultCredentials]


@dataclass(frozen=True)
class SageMakerConfig:
    """Frozen, validated SageMaker configuration.

    ``region`` is ``None`` when neither the options nor the environment set one:
    the AWS profile decides on first use.
    """

    region: Optional[str]
    endpoint_map: Mapping[str, str]
    credentials: CredentialSource = field(repr=False)
    discovery_cache_ttl_in_seconds: float = DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS

    def with_region(self, region: str) -> "SageMakerConfig":
        return SageMakerConfig(
            region=region,
            endpoint_map=self.endpoint_map,
            credentials=self.credentials,
            discovery_cache_ttl_in_seconds=self.discovery_cache_ttl_in_seconds,
        )


def normalize_name(value: str) -> str:
    """Name used for matching: lowercase, dots to dashes.

    SageMaker endpoint names may not contain dots, while Voyage model names may
    (e.g. ``rerank-2.5``), so this makes the two comparable.
    """
    return value.lower().replace(".", "-")


def _configured_region(region: Optional[str], env: Mapping[str, str]) -> Optional[str]:
    """The first of the ``region`` option, ``AWS_REGION`` and ``AWS_DEFAULT_REGION``
    that is set. One that is set but blank is an error, not a reason to use the
    next source: the region decides where requests and their data go, so it must
    never be swapped silently."""
    sources = (
        ("The `region` option", region),
        ("AWS_REGION", env.get("AWS_REGION")),
        ("AWS_DEFAULT_REGION", env.get("AWS_DEFAULT_REGION")),
    )
    for name, value in sources:
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"SageMaker: {name} is set but empty. Set it to an AWS region "
                "(such as us-east-1) or unset it."
            )
        return value.strip()
    return None


def _credential_source(
    aws_access_key_id: Optional[str],
    aws_secret_access_key: Optional[str],
    aws_session_token: Optional[str],
    profile_name: Optional[str],
) -> CredentialSource:
    has_key = aws_access_key_id is not None
    has_secret = aws_secret_access_key is not None
    has_token = aws_session_token is not None
    if profile_name is not None and (has_key or has_secret or has_token):
        raise ValueError(
            "SageMaker: profile_name is mutually exclusive with explicit AWS credentials."
        )
    if has_key != has_secret:
        raise ValueError(
            "SageMaker: aws_access_key_id and aws_secret_access_key must be provided together."
        )
    if has_token and not has_key:
        raise ValueError("SageMaker: aws_session_token is only valid together with the key pair.")
    if has_key:
        return StaticCredentials(aws_access_key_id, aws_secret_access_key, aws_session_token)
    if profile_name is not None:
        return ProfileCredentials(profile_name)
    return DefaultCredentials()


def _cache_ttl(value: Optional[float]) -> float:
    if value is None:
        return DEFAULT_DISCOVERY_CACHE_TTL_IN_SECONDS
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or math.isnan(value)
        or value < 0
    ):
        raise ValueError(
            "SageMaker: discovery_cache_ttl_in_seconds must be a number of seconds, "
            f"0 or more (got {value!r})."
        )
    return value


def parse_sagemaker_options(
    env: Mapping[str, str],
    region: Optional[str] = None,
    endpoint_map: Optional[Mapping[str, str]] = None,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    aws_session_token: Optional[str] = None,
    profile_name: Optional[str] = None,
    discovery_cache_ttl_in_seconds: Optional[float] = None,
) -> SageMakerConfig:
    """Parse the provider options into a validated :class:`SageMakerConfig`.
    Invalid combinations raise ``ValueError`` here."""
    if endpoint_map is None:
        endpoint_map = {}
    if not isinstance(endpoint_map, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in endpoint_map.items()
    ):
        raise ValueError(
            "SageMaker: endpoint_map must map model names to non-empty endpoint names."
        )
    return SageMakerConfig(
        region=_configured_region(region, env),
        endpoint_map=dict(endpoint_map),
        credentials=_credential_source(
            aws_access_key_id, aws_secret_access_key, aws_session_token, profile_name
        ),
        discovery_cache_ttl_in_seconds=_cache_ttl(discovery_cache_ttl_in_seconds),
    )
