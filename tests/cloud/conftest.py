"""Fakes and fixtures for the cloud provider tests.

Nothing here touches the network: HTTP goes to a recording fake session (sync
and async) behind the real ``APIRequestor``, and AWS is replaced by a fake deps
bundle (signer, discovery, profile region) injected through the provider's
deps loader.
"""

import base64
import json
import struct
import threading
from typing import Any, Dict, List, Optional

import pytest
import voyageai
from voyageai.api_resources import api_requestor
from voyageai.cloud import env_provider
from voyageai.cloud.providers import Transport, VoyageApiResponse

REGION = "us-east-1"

EMBED_RESPONSE = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.5, 0.25], "index": 0}],
    "model": "voyage-4-lite",
    "usage": {"total_tokens": 3},
}

RERANK_RESPONSE = {
    "object": "list",
    "data": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
    "model": "rerank-2.5",
    "usage": {"total_tokens": 7},
}

CONTEXTUALIZED_RESPONSE = {
    "object": "list",
    "data": [
        {
            "object": "list",
            "index": 0,
            "data": [
                {"object": "embedding", "embedding": [0.1], "index": 0},
                {"object": "embedding", "embedding": [0.2], "index": 1},
            ],
        }
    ],
    "model": "voyage-context-4",
    "usage": {"total_tokens": 2},
}

MULTIMODAL_RESPONSE = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.5, 0.6], "index": 0}],
    "model": "voyage-multimodal-3.5",
    "usage": {"text_tokens": 1, "image_pixels": 0, "video_pixels": 0, "total_tokens": 1},
}

#: A text-only multimodal input (no PIL / video dependency).
MULTIMODAL_INPUTS = [{"content": [{"type": "text", "text": "hi"}]}]


def b64_floats(values: List[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()


_ISOLATED_VARS = (
    "VOYAGE_API_KEY",
    "VOYAGE_API_KEY_PATH",
    "VOYAGE_CLOUD_PROVIDER",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_ENDPOINT_URL",
    "AWS_ENDPOINT_URL_SAGEMAKER",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """Isolate every test from the developer's environment and AWS files, and
    from providers built by earlier tests."""
    for name in _ISOLATED_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(voyageai, "api_key", None)
    monkeypatch.setattr(voyageai, "api_key_path", None)
    env_provider._reset_environment_providers()
    yield
    env_provider._reset_environment_providers()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class Recorded:
    def __init__(self, method, url, headers, data, timeout):
        self.method = method
        self.url = url
        self.headers = dict(headers)
        self.data = data
        self.timeout = timeout

    @property
    def json(self) -> Any:
        return json.loads(self.data)


class _SyncResponse:
    def __init__(self, status, body, headers):
        self.status_code = status
        self.headers = headers
        self.content = body


class _AsyncResponse:
    def __init__(self, status, body, headers):
        self.status = status
        self.headers = headers
        self._body = body
        self.content = body

    async def read(self):
        return self._body

    def release(self):
        pass


class FakeHTTP:
    """Records every request and answers from a queue (the last answer repeats)."""

    def __init__(self):
        self.requests: List[Recorded] = []
        self._responses: List[tuple] = []
        self._lock = threading.Lock()
        self.proxies: Dict[str, str] = {}

    def respond(self, status=200, body: Any = None, headers: Optional[Dict[str, str]] = None):
        if body is None:
            raw = b""
        elif isinstance(body, (bytes, str)):
            raw = body.encode() if isinstance(body, str) else body
        else:
            raw = json.dumps(body).encode()
        self._responses.append(
            (status, raw, {"Content-Type": "application/json", **(headers or {})})
        )
        return self

    def _next(self, method, url, headers, data, timeout):
        with self._lock:
            self.requests.append(Recorded(method, url, headers, data, timeout))
            if not self._responses:
                raise AssertionError(f"unexpected request: {method} {url}")
            return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]

    # requests.Session surface
    def request(self, method, url, headers=None, data=None, timeout=None, **kwargs):
        return _SyncResponse(*self._next(method, url, headers or {}, data, timeout))

    def close(self):
        pass

    # aiohttp.ClientSession surface
    async def arequest(self, method, url, headers=None, data=None, timeout=None, **kwargs):
        return _AsyncResponse(*self._next(method, url, headers or {}, data, timeout))


class _AioSession:
    def __init__(self, http: FakeHTTP):
        self._http = http

    async def request(self, **kwargs):
        return await self._http.arequest(**kwargs)


@pytest.fixture
def http(monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setattr(api_requestor, "_thread_context", threading.local())
    monkeypatch.setattr(voyageai, "requestssession", lambda: fake)
    token = voyageai.aiosession.set(_AioSession(fake))
    yield fake
    voyageai.aiosession.reset(token)


# ---------------------------------------------------------------------------
# Generic provider / transport fakes
# ---------------------------------------------------------------------------


class FakeAuth:
    """Signs by stamping a per-attempt counter, so retries are visibly re-signed."""

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def build_headers(self, method, url, data, headers):
        self.calls.append({"method": method, "url": url, "data": data, "headers": dict(headers)})
        return {
            **headers,
            "Authorization": f"FAKE-SIG {len(self.calls)}",
            "X-Amz-Date": f"attempt-{len(self.calls)}",
        }


class FakeProvider:
    """Routes models listed in ``serves`` to a fake transport; declines models in
    ``declines``; raises the configured error for everything else."""

    name = "fake"

    def __init__(self, serves=(), declines=(), error=None, handler=None, base_url=None):
        self.serves = set(serves)
        self.declines = set(declines)
        self.error = error
        self.auth = FakeAuth()
        self.handler = handler
        self.base_url = base_url or "https://backend.example/endpoints/e1"
        self.resolved: List[str] = []

    def resolve(self, model):
        self.resolved.append(model)
        if model in self.serves:
            return Transport(
                base_url=self.base_url,
                auth=self.auth,
                path="/invocations",
                response_handler=self.handler,
            )
        if model in self.declines:
            return None
        if self.error is not None:
            raise self.error
        raise AssertionError(f"unexpected model {model}")


def identity_handler(status, body, headers):
    return VoyageApiResponse(status, body)


# ---------------------------------------------------------------------------
# Fake AWS
# ---------------------------------------------------------------------------

PRODUCT_IDS = {
    "voyage-4-lite": "prod-y4kaj66a6dlao",
    "voyage-4-large": "prod-tzspioupwl2d2",
    "rerank-2.5": "prod-chjskxbogjvnu",
    "voyage-context-4": "prod-ell6n53ftqwx4",
    "voyage-multimodal-3": "prod-mxpd3mkajgdda",
    "voyage-multimodal-3.5": "prod-ujpah6ilhroas",
}


class FakeDiscovery:
    """A fake SageMaker account. ``endpoints`` maps endpoint name ->
    ``{"model": <model whose ProductId the package carries> | None, "tag": ... }``."""

    def __init__(self, endpoints: Dict[str, Dict[str, Any]], deny: bool = False):
        self.endpoints = endpoints
        self.deny = deny
        self.calls = {"list": 0, "product_id": 0, "tag": 0}
        self._lock = threading.Lock()

    def _maybe_deny(self, action):
        if self.deny:
            from voyageai.cloud.providers import ProviderResolutionError

            raise ProviderResolutionError(f"denied {action}", "authentication")

    def list_in_service_endpoint_names(self):
        with self._lock:
            self.calls["list"] += 1
        self._maybe_deny("sagemaker:ListEndpoints")
        return list(self.endpoints)

    def get_endpoint_product_id(self, name):
        with self._lock:
            self.calls["product_id"] += 1
        model = self.endpoints[name].get("model")
        return PRODUCT_IDS.get(model) if model else self.endpoints[name].get("product_id")

    def get_endpoint_model_tag(self, name):
        with self._lock:
            self.calls["tag"] += 1
        return self.endpoints[name].get("tag")


class FakeSigner:
    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def sign(self, method, url, headers, body):
        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        return {
            **headers,
            "Authorization": "AWS4-HMAC-SHA256 Credential=AKIDFAKE/20260101/us-east-1/sagemaker",
            "X-Amz-Date": f"2026010{len(self.calls)}T000000Z",
        }


class FakeAwsDeps:
    def __init__(self, discovery: FakeDiscovery, profile_region: Optional[str] = None):
        self.discovery = discovery
        self.signer = FakeSigner()
        self.profile_region = profile_region
        self.configs: List[Any] = []
        self.loads = 0

    def create_signer(self, config):
        self.configs.append(config)
        return self.signer

    def create_discovery(self, config):
        self.configs.append(config)
        return self.discovery

    def resolve_region(self, config):
        if isinstance(self.profile_region, Exception):
            raise self.profile_region
        return self.profile_region


@pytest.fixture
def aws(monkeypatch):
    """A fake AWS account with two Marketplace endpoints, injected wherever a
    SageMakerProvider loads its AWS deps (including VOYAGE_CLOUD_PROVIDER=aws)."""
    discovery = FakeDiscovery(
        {
            "voyage-4-lite-ep": {"model": "voyage-4-lite"},
            "rerank-ep": {"model": "rerank-2.5"},
        }
    )
    deps = FakeAwsDeps(discovery)

    def loader():
        deps.loads += 1
        return deps

    from voyageai.cloud.aws import provider as provider_module

    monkeypatch.setattr(provider_module, "load_aws_deps", loader)
    return deps
