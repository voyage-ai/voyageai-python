"""The AWS SageMaker provider: the single object the client talks to.

Everything SageMaker-specific hangs off here (configuration, credentials,
endpoint discovery, SigV4 signing, the containers' response quirks) and the
client sees only :meth:`SageMakerProvider.resolve` returning a
:class:`~voyageai.cloud.providers.Transport`.

Configuration is parsed and validated at construction, so a typo fails there,
not on the first call; only a region left to the AWS profile is checked on the
first call. ``botocore`` and the credential / discovery machinery are built
lazily on the first :meth:`~SageMakerProvider.resolve`: importing this module,
and constructing the provider, never requires ``botocore``.

This provider never declines a model: one it cannot place raises a
:class:`~voyageai.cloud.providers.ProviderResolutionError`, and the client
decides between the API fallback and propagation. A SageMaker user has deployed,
and pays for, specific endpoints; a typo in ``endpoint_map`` silently billing the
hosted API instead would hide a real misconfiguration.

Kept in lockstep with the TypeScript SDK's ``src/cloud/aws/provider.ts``.
"""

import os
import threading
from typing import Callable, Dict, Mapping, Optional

from voyageai.cloud.aws.aws_deps import AwsDeps, SageMakerSigner, load_aws_deps
from voyageai.cloud.aws.config import (
    MISSING_REGION_MESSAGE,
    SageMakerConfig,
    parse_sagemaker_options,
)
from voyageai.cloud.aws.product_map import PRODUCT_MAP
from voyageai.cloud.aws.resolver import SageMakerEndpointResolver
from voyageai.cloud.aws.responses import sagemaker_response_handler
from voyageai.cloud.providers import Transport


def endpoint_base_url(region: str, endpoint_name: str) -> str:
    """Runtime URL of an endpoint (standard AWS partition)."""
    return f"https://runtime.sagemaker.{region}.amazonaws.com/endpoints/{endpoint_name}"


class _SigV4Auth:
    """The transport's :class:`~voyageai.cloud.providers.AuthStrategy`: signs
    every attempt with the provider's single signer."""

    def __init__(self, signer: SageMakerSigner) -> None:
        self._signer = signer

    def build_headers(
        self, method: str, url: str, data: Optional[bytes], headers: Dict[str, str]
    ) -> Dict[str, str]:
        to_sign = {**headers, "Accept": "application/json"}
        return self._signer.sign(method, url, to_sign, data if data is not None else b"")


class SageMakerProvider:
    """Routes Voyage model names to SageMaker real-time endpoints.

    Args:
        region: AWS region of the endpoints. Falls back to ``AWS_REGION`` /
            ``AWS_DEFAULT_REGION``, then to the region of the AWS profile.
        endpoint_map: Explicit ``model name -> endpoint name`` entries,
            consulted before discovery. The escape hatch for invoke-only IAM
            roles, endpoints that cannot be tagged, or picking one of several
            endpoints serving the same model; listed models need only
            ``sagemaker:InvokeEndpoint``. Code only: never read from the
            environment.
        aws_access_key_id: Explicit static credentials.
        aws_secret_access_key: Required together with ``aws_access_key_id``.
        aws_session_token: Optional; only valid together with the key pair.
        profile_name: Named AWS profile. Mutually exclusive with explicit keys.
        discovery_cache_ttl_in_seconds: How long the discovery result for a
            model (the endpoint found, or the resolution error) is reused before
            discovery runs again. ``0`` disables the cache, ``math.inf`` keeps
            results for the life of the provider. Defaults to 300.
    """

    #: Provider alias, also the ``VOYAGE_CLOUD_PROVIDER`` value; used in the
    #: API-fallback warning.
    name = "aws"

    def __init__(
        self,
        region: Optional[str] = None,
        endpoint_map: Optional[Mapping[str, str]] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        profile_name: Optional[str] = None,
        discovery_cache_ttl_in_seconds: Optional[float] = None,
        *,
        _env: Optional[Mapping[str, str]] = None,
        _deps_loader: Optional[Callable[[], AwsDeps]] = None,
        _product_map: Optional[Mapping[str, str]] = None,
    ) -> None:
        # Static credentials live only in this private config (kept out of
        # every repr) and in the botocore session built from it.
        self.__config = parse_sagemaker_options(
            os.environ if _env is None else _env,
            region=region,
            endpoint_map=endpoint_map,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            profile_name=profile_name,
            discovery_cache_ttl_in_seconds=discovery_cache_ttl_in_seconds,
        )
        self._deps_loader = _deps_loader or load_aws_deps
        self._product_map = PRODUCT_MAP if _product_map is None else _product_map
        self._reset_runtime()

    def _reset_runtime(self) -> None:
        """The state built on first use: never copied, always rebuilt."""
        self._lock = threading.Lock()
        self._deps: Optional[AwsDeps] = None
        self._resolved_config: Optional[SageMakerConfig] = None
        self._resolver: Optional[SageMakerEndpointResolver] = None
        self._auth: Optional[_SigV4Auth] = None

    def __getstate__(self) -> Dict[str, object]:
        # Pickling and deep-copying keep a client usable in worker processes
        # (multiprocessing, Ray, LlamaIndex num_workers): only the parsed options
        # travel; the lock, botocore session, resolver and signer are rebuilt on
        # first use by the copy.
        return {
            "config": self.__config,
            "deps_loader": self._deps_loader,
            "product_map": self._product_map,
        }

    def __setstate__(self, state: Dict[str, object]) -> None:
        self.__config = state["config"]
        self._deps_loader = state["deps_loader"]
        self._product_map = state["product_map"]
        self._reset_runtime()

    def __repr__(self) -> str:
        return f"SageMakerProvider(region={self.__config.region!r})"

    def resolve(self, model: str) -> Transport:
        """Resolve ``model`` to a transport for its endpoint, or raise.

        Never returns ``None``. Raises
        :class:`~voyageai.cloud.providers.ProviderResolutionError` for no or an
        ambiguous endpoint and missing discovery permissions; any other error
        (missing region, missing ``botocore``, throttling, network) as is.
        """
        config, resolver, auth = self._machinery()
        endpoint_name = resolver.resolve(model)
        return Transport(
            base_url=endpoint_base_url(config.region, endpoint_name),
            path="/invocations",
            auth=auth,
            response_handler=sagemaker_response_handler(model, endpoint_name, config.region),
        )

    # -- internals ---------------------------------------------------------

    def _machinery(self):
        """Build the region, resolver and signer once, under the lock.

        This is where ``botocore`` is first required, so a missing extra raises
        the curated ImportError on the first SageMaker call. A region found
        nowhere is a plain error (never a resolution error, so no fallback hides
        it) and is not remembered, so fixing the profile takes effect.
        """
        with self._lock:
            if self._resolver is None:
                if self._deps is None:
                    self._deps = self._deps_loader()
                config = self.__config
                if config.region is None:
                    config = config.with_region(self._profile_region(self._deps))
                self._resolver = SageMakerEndpointResolver(
                    region=config.region,
                    endpoint_map=config.endpoint_map,
                    discovery_cache_ttl_in_seconds=config.discovery_cache_ttl_in_seconds,
                    discovery=self._deps.create_discovery(config),
                    product_map=self._product_map,
                )
                self._auth = _SigV4Auth(self._deps.create_signer(config))
                self._resolved_config = config
            return self._resolved_config, self._resolver, self._auth

    def _profile_region(self, deps: AwsDeps) -> str:
        cause: Optional[BaseException] = None
        try:
            region = deps.resolve_region(self.__config)
            if region is not None and region.strip():
                return region.strip()
        except Exception as e:  # botocore ProfileNotFound and friends
            cause = e
        raise ValueError(MISSING_REGION_MESSAGE) from cause
