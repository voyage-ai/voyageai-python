"""The real botocore deps: SigV4 signing, discovery calls, profile region.
Stubbed with botocore's Stubber; no network."""

import pytest

botocore = pytest.importorskip("botocore")

import voyageai  # noqa: E402
from botocore.stub import Stubber  # noqa: E402
from voyageai import error  # noqa: E402
from voyageai.cloud import ProviderResolutionError  # noqa: E402
from voyageai.cloud.aws.aws_deps import load_aws_deps  # noqa: E402
from voyageai.cloud.aws.config import parse_sagemaker_options  # noqa: E402

from tests.cloud.conftest import EMBED_RESPONSE  # noqa: E402

STATIC = dict(aws_access_key_id="AKIDEXAMPLE", aws_secret_access_key="wJalrXUtnFEMI/K7MDENG")


def config(**kwargs):
    return parse_sagemaker_options({}, region="us-east-1", **{**STATIC, **kwargs})


def test_signer_signs_the_forwarded_headers_with_sigv4():
    signer = load_aws_deps().create_signer(config(aws_session_token="SESSION"))
    url = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/ep/invocations"
    headers = signer.sign(
        "post",
        url,
        {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "voyageai-python/0.0",
            "X-Voyage-Model": "voyage-4-lite",
            "X-Voyage-Wrapper": "langchain/0.3.0",
        },
        b'{"input": ["x"]}',
    )
    auth = headers["Authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/sagemaker/aws4_request" in auth
    signed = auth.split("SignedHeaders=")[1].split(",")[0].split(";")
    assert {"content-type", "accept", "host", "x-voyage-model", "x-voyage-wrapper"} <= set(signed)
    assert "user-agent" not in signed  # botocore never signs it; sent as is
    assert headers["X-Amz-Security-Token"] == "SESSION"
    assert "X-Amz-Date" in headers


def test_end_to_end_with_real_signing(http):
    http.respond(200, EMBED_RESPONSE)
    client = voyageai.SageMakerClient(
        region="us-east-1", endpoint_map={"voyage-4-lite": "my-ep"}, **STATIC
    )

    client.embed(["x"], model="voyage-4-lite")
    client.embed(["x"], model="voyage-4-lite")

    first, second = http.requests
    assert (
        first.url == "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-ep/invocations"
    )
    assert first.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
    assert "Bearer" not in repr(first.headers)
    assert first.headers["X-Voyage-Model"] == "voyage-4-lite"


def _stub_discovery(cfg):
    discovery = load_aws_deps().create_discovery(cfg)
    return discovery, Stubber(discovery._client)


def test_discovery_reads_the_product_id_chain_and_tags():
    discovery, stub = _stub_discovery(config())
    arn = "arn:aws:sagemaker:us-east-1:123:endpoint/ep"
    stub.add_response(
        "list_endpoints",
        {
            "Endpoints": [
                {
                    "EndpointName": "ep",
                    "EndpointArn": arn,
                    "CreationTime": "2026-01-01",
                    "LastModifiedTime": "2026-01-01",
                    "EndpointStatus": "InService",
                }
            ]
        },
        {"StatusEquals": "InService"},
    )
    stub.add_response(
        "describe_endpoint",
        {
            "EndpointName": "ep",
            "EndpointArn": arn,
            "EndpointConfigName": "cfg",
            "EndpointStatus": "InService",
            "CreationTime": "2026-01-01",
            "LastModifiedTime": "2026-01-01",
        },
        {"EndpointName": "ep"},
    )
    stub.add_response(
        "describe_endpoint_config",
        {
            "EndpointConfigName": "cfg",
            "EndpointConfigArn": "arn:aws:sagemaker:us-east-1:123:endpoint-config/cfg",
            "ProductionVariants": [{"VariantName": "v", "ModelName": "model-1"}],
            "CreationTime": "2026-01-01",
        },
        {"EndpointConfigName": "cfg"},
    )
    stub.add_response(
        "describe_model",
        {
            "ModelName": "model-1",
            "ModelArn": "arn:aws:sagemaker:us-east-1:123:model/model-1",
            "CreationTime": "2026-01-01",
            "Containers": [{"ModelPackageName": "arn:pkg"}],
        },
        {"ModelName": "model-1"},
    )
    stub.add_response(
        "describe_model_package",
        {
            "ModelPackageName": "pkg",
            "ModelPackageArn": "arn:pkg",
            "CreationTime": "2026-01-01",
            "ModelPackageStatus": "Completed",
            "ModelPackageStatusDetails": {"ValidationStatuses": [], "ImageScanStatuses": []},
            "InferenceSpecification": {
                "Containers": [{"Image": "img", "ProductId": "prod-y4kaj66a6dlao"}],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
            },
        },
        {"ModelPackageName": "arn:pkg"},
    )
    stub.add_response(
        "list_tags",
        {"Tags": [{"Key": "voyageai:model", "Value": "voyage-4-lite"}]},
        {"ResourceArn": arn},
    )
    with stub:
        assert discovery.list_in_service_endpoint_names() == ["ep"]
        assert discovery.get_endpoint_product_id("ep") == "prod-y4kaj66a6dlao"
        assert discovery.get_endpoint_model_tag("ep") == "voyage-4-lite"
    stub.assert_no_pending_responses()


@pytest.mark.parametrize("code", ["AccessDeniedException", "AccessDenied"])
def test_access_denied_is_an_authentication_resolution_error(code):
    discovery, stub = _stub_discovery(config())
    stub.add_client_error("list_endpoints", service_error_code=code, http_status_code=400)
    with stub, pytest.raises(ProviderResolutionError, match="sagemaker:ListEndpoints") as raised:
        discovery.list_in_service_endpoint_names()
    assert raised.value.kind == "authentication"


def test_throttling_propagates_as_is():
    discovery, stub = _stub_discovery(config())
    stub.add_client_error("list_endpoints", service_error_code="ThrottlingException")
    with stub, pytest.raises(botocore.exceptions.ClientError):
        discovery.list_in_service_endpoint_names()


def test_no_credentials_is_a_plain_authentication_error(monkeypatch):
    cfg = parse_sagemaker_options({}, region="us-east-1")
    signer = load_aws_deps().create_signer(cfg)
    with pytest.raises(error.AuthenticationError, match="No AWS credentials found"):
        signer.sign("post", "https://runtime.sagemaker.us-east-1.amazonaws.com/x", {}, b"")


def test_discovery_client_honors_aws_endpoint_url_sagemaker(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_SAGEMAKER", "https://sagemaker.proxy.example")
    discovery = load_aws_deps().create_discovery(config())
    assert discovery._client.meta.endpoint_url == "https://sagemaker.proxy.example"


def test_profile_region(tmp_path, monkeypatch):
    (tmp_path / "aws-config").write_text(
        "[default]\nregion = ap-southeast-2\n[profile dev]\nregion = eu-north-1\n"
    )
    deps = load_aws_deps()
    assert deps.resolve_region(parse_sagemaker_options({})) == "ap-southeast-2"
    assert deps.resolve_region(parse_sagemaker_options({}, profile_name="dev")) == "eu-north-1"
    monkeypatch.setenv("AWS_PROFILE", "dev")
    assert deps.resolve_region(parse_sagemaker_options({})) == "eu-north-1"


def test_clients_with_a_provider_pickle_and_deepcopy_and_keep_working(http):
    import copy
    import pickle

    http.respond(200, EMBED_RESPONSE)
    client = voyageai.SageMakerClient(
        region="us-east-1", endpoint_map={"voyage-4-lite": "my-ep"}, **STATIC
    )
    client.embed(["x"], model="voyage-4-lite")  # builds the session, resolver, signer

    for clone in (pickle.loads(pickle.dumps(client)), copy.deepcopy(client)):
        assert clone.provider is not client.provider
        clone.embed(["x"], model="voyage-4-lite")
        assert http.requests[-1].url.endswith("/endpoints/my-ep/invocations")
        assert (
            http.requests[-1]
            .headers["Authorization"]
            .startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
        )


def test_clients_with_an_environment_provider_pickle(monkeypatch):
    import pickle

    monkeypatch.setenv("VOYAGE_CLOUD_PROVIDER", "aws")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    clone = pickle.loads(pickle.dumps(voyageai.Client(api_key="pa-key")))

    assert "eu-west-1" in repr(clone.provider)
    assert clone._provider_from_environment  # still never falls back
