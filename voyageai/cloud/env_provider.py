"""Cloud provider selection from the environment.

A client constructed without a ``provider`` argument reads
``VOYAGE_CLOUD_PROVIDER``, the same way it reads ``VOYAGE_API_KEY``. The choice
is made here, inside the SDK, from deployment configuration only, so code that
builds its own client (LangChain, LlamaIndex and other integrations) reaches a
cloud provider without any change and without knowing about providers.

Values are shared with the TypeScript SDK:

* unset, empty or ``voyage``: the Voyage API;
* ``aws``: SageMaker, configured from the standard AWS environment (region from
  ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` or the AWS profile, credentials from
  the default chain including ``AWS_PROFILE``, endpoints found by discovery or
  the ``voyageai:model`` endpoint tag). There is no environment form of
  ``endpoint_map``: an explicit map is passed in code;
* ``azure``, ``gcp``: reserved.

The variable is read when a client is constructed, so a misconfiguration (an
unknown value, a region that is set but empty) fails there.

A provider chosen here never falls back to the Voyage API: a model it cannot
serve fails with its :class:`~voyageai.cloud.providers.ProviderResolutionError`,
even when a Voyage API key is set, so the input stays in the chosen cloud.
"""

import json
import os
import threading
from typing import Dict, Mapping, Optional

from voyageai.cloud.providers import Provider

#: Environment variable that selects the provider of clients created without one.
PROVIDER_ENV_VAR = "VOYAGE_CLOUD_PROVIDER"

#: Provider aliases reserved for clouds this version does not support yet.
_RESERVED_ALIASES = ("azure", "gcp")

#: Variables a provider built from the environment depends on: clients built
#: while they hold the same values share one provider.
_CACHE_KEY_VARS = (PROVIDER_ENV_VAR, "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE")

_cache: Dict[str, Optional[Provider]] = {}
_lock = threading.Lock()


def provider_from_env(env: Optional[Mapping[str, str]] = None) -> Optional[Provider]:
    """Build the provider named by ``VOYAGE_CLOUD_PROVIDER``, or ``None`` for the
    Voyage API. Raises ``ValueError`` for reserved or unknown values, and when
    the named provider is misconfigured."""
    if env is None:
        env = os.environ
    alias = (env.get(PROVIDER_ENV_VAR) or "").strip()
    if alias in ("", "voyage"):
        return None
    if alias == "aws":
        # Never imports botocore: the provider loads it on first use.
        from voyageai.cloud.aws.provider import SageMakerProvider

        return SageMakerProvider(_env=env)
    if alias in _RESERVED_ALIASES:
        raise ValueError(
            f"{PROVIDER_ENV_VAR}={alias}: the '{alias}' provider is reserved but not yet "
            "available in this version of voyageai."
        )
    raise ValueError(f"{PROVIDER_ENV_VAR}={alias}: unknown provider. Use one of: voyage, aws.")


def environment_provider(env: Optional[Mapping[str, str]] = None) -> Optional[Provider]:
    """The provider of a client constructed now without a ``provider`` argument.

    Clients built from the same settings share one provider instance, so
    endpoint discovery and credential loading run once per process, even when an
    integration builds a new client per call. A failed build is not remembered.
    """
    if env is None:
        env = os.environ
    key = json.dumps([env.get(name) for name in _CACHE_KEY_VARS])
    with _lock:
        if key not in _cache:
            _cache[key] = provider_from_env(env)
        return _cache[key]


def _reset_environment_providers() -> None:
    """Forget the providers built from the environment (test helper)."""
    with _lock:
        _cache.clear()
