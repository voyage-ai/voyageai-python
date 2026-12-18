"""Lazy ``botocore`` loader.

This is the ONLY module that imports ``botocore``. It is optional for
``voyageai``: only SageMaker users install it (``pip install "voyageai[aws]"``).
:func:`load_aws_deps` imports it on first SageMaker use, which keeps
``import voyageai`` and constructing the provider cheap for everyone else, and
raises a curated ``ImportError`` when it is missing.

The returned :class:`AwsDeps` bundle builds the three things the provider needs
(signer, discovery, profile region); tests inject a fake one.

Kept in lockstep with the TypeScript SDK's ``src/cloud/aws/awsDeps.ts``.
"""

import threading
from typing import Dict, List, Optional, Protocol

from voyageai.cloud.aws.config import (
    ProfileCredentials,
    SageMakerConfig,
    StaticCredentials,
)
from voyageai.cloud.aws.resolver import SageMakerDiscovery
from voyageai.cloud.providers import ProviderResolutionError
from voyageai.error import AuthenticationError

#: Install hint shown when botocore is missing.
AWS_INSTALL_HINT = 'pip install "voyageai[aws]"'

#: Endpoint tag used by the resolver's tie-break.
MODEL_TAG_KEY = "voyageai:model"

#: Connect / read timeouts of the discovery client, in seconds. The client
#: additionally bounds the whole resolution by its own ``timeout``.
DISCOVERY_CONNECT_TIMEOUT = 10
DISCOVERY_READ_TIMEOUT = 30

_ACCESS_DENIED_CODES = frozenset({"AccessDeniedException", "AccessDenied"})

_NO_CREDENTIALS_MESSAGE = (
    "No AWS credentials found for SageMaker. Configure credentials via the SageMakerProvider "
    "arguments, the AWS environment variables, a profile, or an IAM role."
)


class SageMakerSigner(Protocol):
    def sign(self, method: str, url: str, headers: Dict[str, str], body: bytes) -> Dict[str, str]:
        """Sign a request with SigV4 and return the complete header set to send."""
        ...


class AwsDeps(Protocol):
    """Factory bundle produced by :func:`load_aws_deps`; injectable for testing."""

    def create_signer(self, config: SageMakerConfig) -> SageMakerSigner: ...

    def create_discovery(self, config: SageMakerConfig) -> SageMakerDiscovery: ...

    def resolve_region(self, config: SageMakerConfig) -> Optional[str]:
        """The region of the config's AWS profile (``profile_name``, else
        ``AWS_PROFILE``, else ``default``), or ``None``. Used only when neither
        the options nor the environment set a region."""
        ...


def load_aws_deps() -> AwsDeps:
    """Import botocore and return the real factories, or raise a curated ImportError."""
    try:
        import botocore  # noqa: F401
        import botocore.auth  # noqa: F401
        import botocore.awsrequest  # noqa: F401
        import botocore.config  # noqa: F401
        import botocore.exceptions  # noqa: F401
        import botocore.session  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "The package `botocore` is required for AWS SageMaker support. "
            f"Install it with: {AWS_INSTALL_HINT}"
        ) from e
    return _BotocoreDeps()


def _session(config: SageMakerConfig):
    """A botocore session for the configured credential source."""
    import botocore.session

    credentials = config.credentials
    if isinstance(credentials, ProfileCredentials):
        session = botocore.session.Session(profile=credentials.profile_name)
    else:
        session = botocore.session.Session()
    if isinstance(credentials, StaticCredentials):
        session.set_credentials(
            credentials.access_key_id,
            credentials.secret_access_key,
            credentials.session_token,
        )
    if config.region is not None:
        session.set_config_variable("region", config.region)
    return session


class _BotocoreSigner:
    """SigV4 signer; credentials are read from the session per request, so
    rotating IAM-role credentials stay valid."""

    def __init__(self, session, region: str) -> None:
        self._session = session
        self._region = region

    def sign(self, method: str, url: str, headers: Dict[str, str], body: bytes) -> Dict[str, str]:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        credentials = self._session.get_credentials()
        if credentials is None:
            raise AuthenticationError(_NO_CREDENTIALS_MESSAGE)
        request = AWSRequest(method=method.upper(), url=url, data=body, headers=dict(headers))
        SigV4Auth(credentials.get_frozen_credentials(), "sagemaker", self._region).add_auth(request)
        return dict(request.headers.items())


class _BotocoreDiscovery:
    """SageMaker control-plane calls for the resolver."""

    def __init__(self, session, region: str) -> None:
        from botocore.config import Config

        # botocore >= 1.31 honors AWS_ENDPOINT_URL_SAGEMAKER here.
        self._client = session.create_client(
            "sagemaker",
            region_name=region,
            config=Config(
                connect_timeout=DISCOVERY_CONNECT_TIMEOUT,
                read_timeout=DISCOVERY_READ_TIMEOUT,
            ),
        )
        self._endpoint_arns: Dict[str, Optional[str]] = {}

    def _call(self, action: str, fn):
        """Run one AWS call, turning a permission failure into a resolution error."""
        import botocore.exceptions

        try:
            return fn()
        except botocore.exceptions.NoCredentialsError as e:
            raise AuthenticationError(_NO_CREDENTIALS_MESSAGE) from e
        except botocore.exceptions.ClientError as e:
            if e.response.get("Error", {}).get("Code") in _ACCESS_DENIED_CODES:
                raise ProviderResolutionError(
                    "AWS credentials lack permission for SageMaker endpoint discovery "
                    f"({action}). Grant sagemaker:ListEndpoints, DescribeEndpoint, "
                    "DescribeEndpointConfig, DescribeModel, DescribeModelPackage, and ListTags "
                    "(in addition to sagemaker:InvokeEndpoint), or bypass discovery entirely by "
                    "providing an explicit endpoint_map (which needs only "
                    "sagemaker:InvokeEndpoint).",
                    "authentication",
                ) from e
            raise

    def list_in_service_endpoint_names(self) -> List[str]:
        def call() -> List[str]:
            names: List[str] = []
            paginator = self._client.get_paginator("list_endpoints")
            for page in paginator.paginate(StatusEquals="InService"):
                for endpoint in page.get("Endpoints", []):
                    name = endpoint.get("EndpointName")
                    if name:
                        names.append(name)
                        self._endpoint_arns[name] = endpoint.get("EndpointArn")
            return names

        return self._call("sagemaker:ListEndpoints", call)

    def _describe_endpoint(self, endpoint_name: str) -> dict:
        endpoint = self._call(
            "sagemaker:DescribeEndpoint",
            lambda: self._client.describe_endpoint(EndpointName=endpoint_name),
        )
        self._endpoint_arns[endpoint_name] = endpoint.get("EndpointArn")
        return endpoint

    def get_endpoint_product_id(self, endpoint_name: str) -> Optional[str]:
        config_name = self._describe_endpoint(endpoint_name).get("EndpointConfigName")
        if not config_name:
            return None
        endpoint_config = self._call(
            "sagemaker:DescribeEndpointConfig",
            lambda: self._client.describe_endpoint_config(EndpointConfigName=config_name),
        )
        # A single endpoint serves one model; take the first production variant.
        variants = endpoint_config.get("ProductionVariants") or []
        model_name = variants[0].get("ModelName") if variants else None
        if not model_name:
            return None
        model = self._call(
            "sagemaker:DescribeModel",
            lambda: self._client.describe_model(ModelName=model_name),
        )
        # Marketplace deploys populate PrimaryContainer; console-created ones
        # populate Containers[0]. Check both.
        container = model.get("PrimaryContainer") or (model.get("Containers") or [None])[0]
        package_name = (container or {}).get("ModelPackageName")
        if not package_name:
            # Not backed by a model package (self-built model).
            return None
        package = self._call(
            "sagemaker:DescribeModelPackage",
            lambda: self._client.describe_model_package(ModelPackageName=package_name),
        )
        containers = (package.get("InferenceSpecification") or {}).get("Containers") or []
        # No ProductId: not a Marketplace product (e.g. a self-built package).
        return containers[0].get("ProductId") if containers else None

    def get_endpoint_model_tag(self, endpoint_name: str) -> Optional[str]:
        if endpoint_name in self._endpoint_arns:
            arn = self._endpoint_arns[endpoint_name]
        else:
            arn = self._describe_endpoint(endpoint_name).get("EndpointArn")
        if not arn:
            return None

        def call() -> Optional[str]:
            paginator = self._client.get_paginator("list_tags")
            for page in paginator.paginate(ResourceArn=arn):
                for tag in page.get("Tags", []):
                    if tag.get("Key") == MODEL_TAG_KEY:
                        return tag.get("Value")
            return None

        return self._call("sagemaker:ListTags", call)


class _BotocoreDeps:
    """Real factories. One instance per provider: the signer and the discovery
    share its botocore session, so credentials are loaded once."""

    def __init__(self) -> None:
        self._session = None
        self._lock = threading.Lock()

    def _shared_session(self, config: SageMakerConfig):
        with self._lock:
            if self._session is None:
                self._session = _session(config)
            return self._session

    def create_signer(self, config: SageMakerConfig) -> SageMakerSigner:
        return _BotocoreSigner(self._shared_session(config), config.region)

    def create_discovery(self, config: SageMakerConfig) -> SageMakerDiscovery:
        return _BotocoreDiscovery(self._shared_session(config), config.region)

    def resolve_region(self, config: SageMakerConfig) -> Optional[str]:
        import botocore.session

        profile = (
            config.credentials.profile_name
            if isinstance(config.credentials, ProfileCredentials)
            else None
        )
        # Session(profile=None) follows AWS_PROFILE, else the default profile.
        return botocore.session.Session(profile=profile).get_config_variable("region")
