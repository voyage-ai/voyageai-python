"""SageMaker response translation: error mapping and envelope normalization.
Mirrors the TypeScript ``sagemaker-errors.test.ts`` and ``normalize.test.ts``."""

import pytest
from voyageai.cloud.aws.responses import map_sagemaker_error, sagemaker_response_handler
from voyageai.cloud.normalize import normalize_embedding_body, strip_unknown_top_level_keys

SUFFIX = " (endpoint 'ep', region 'us-east-1')"


def mapped(status, body=None, headers=None):
    return map_sagemaker_error("ep", "us-east-1", status, body, headers or {})


@pytest.mark.parametrize(
    "original,status,detail",
    [
        (400, 400, "SageMaker invalid request: bad input"),
        (401, 401, "SageMaker authentication error: bad input"),
        (422, 422, "SageMaker malformed request: bad input"),
        (429, 429, "SageMaker rate limit exceeded: bad input"),
        (None, 424, "SageMaker model error: bad input"),
    ],
)
def test_model_error_is_remapped_to_the_container_status(original, status, detail):
    body = {"ErrorCode": "ModelError", "OriginalMessage": "bad input"}
    if original is not None:
        body["OriginalStatusCode"] = original
    result = mapped(424, body)
    assert result.status == status
    assert result.body == {"detail": detail + SUFFIX, "sagemaker_error": body}


@pytest.mark.parametrize(
    "status,body,headers,expected_status,detail",
    [
        (
            400,
            {"__type": "com.amazon#ThrottlingException", "message": "slow"},
            {},
            429,
            "SageMaker throttling / rate limit exceeded",
        ),
        (429, None, {}, 429, "SageMaker throttling / rate limit exceeded"),
        (
            403,
            {"message": "sig"},
            {"x-amzn-ErrorType": "InvalidSignatureException:http://x"},
            403,
            "SageMaker authentication error: sig",
        ),
        (
            400,
            {"__type": "ExpiredTokenException"},
            {},
            400,
            "SageMaker authentication error: ExpiredTokenException",
        ),
        (500, {"ErrorCode": "ModelNotReadyException"}, {}, 503, "SageMaker model not ready"),
        (503, {}, {}, 503, "SageMaker service unavailable"),
        (502, None, {}, 502, "SageMaker service unavailable"),
        (500, {"Message": "boom"}, {}, 500, "SageMaker internal failure: boom"),
        (
            400,
            {"ErrorCode": "ValidationError", "Message": "input too long"},
            {},
            400,
            "SageMaker validation error: input too long",
        ),
        (418, {"Message": "teapot"}, {}, 418, "SageMaker request failed: teapot"),
    ],
)
def test_error_mapping(status, body, headers, expected_status, detail):
    result = mapped(status, body, headers)
    assert result.status == expected_status
    assert result.body["detail"] == detail + SUFFIX


@pytest.mark.parametrize(
    "body",
    [
        {"ErrorCode": "NO_SUCH_ENDPOINT", "Message": "Endpoint ep not found"},
        {"__type": "ValidationException", "message": "Endpoint ep of account 1 not found."},
    ],
)
def test_missing_endpoint(body):
    result = mapped(400, body)
    assert result.status == 400
    assert result.body["detail"] == "SageMaker endpoint 'ep' not found in region 'us-east-1'."


def test_handler_normalizes_success_per_model_family():
    embed = sagemaker_response_handler("voyage-multimodal-3", "ep", "us-east-1")
    body = {"data": [[0.1, 0.2]], "usage": {"text_tokens": 1, "total_tokens": 1}, "inference_ms": 4}
    status, normalized = embed(200, body, {})
    assert status == 200
    assert normalized == {
        "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0, "text": None}],
        "usage": {"text_tokens": 1, "total_tokens": 1, "image_pixels": 0, "video_pixels": 0},
    }

    rerank = sagemaker_response_handler("rerank-2.5", "ep", "us-east-1")
    rerank_body = {"data": [{"index": 0, "relevance_score": 1.0}], "total_ms": 3}
    assert rerank(200, rerank_body, {}).body == {"data": [{"index": 0, "relevance_score": 1.0}]}

    context = sagemaker_response_handler("voyage-context-4", "ep", "us-east-1")
    context_body = {"data": [], "chunker_version": "1", "inference_ms": 1}
    assert context(200, context_body, {}).body == {"data": [], "chunker_version": "1"}


def test_handler_maps_failures():
    handler = sagemaker_response_handler("voyage-4-lite", "ep", "us-east-1")
    assert handler(429, None, {}).status == 429


def test_normalize_wraps_bare_base64_strings_and_keeps_api_shapes():
    body = {"data": ["AAAA"], "usage": {"total_tokens": 1}}
    assert normalize_embedding_body(body, multimodal=False)["data"] == [
        {"object": "embedding", "embedding": "AAAA", "index": 0, "text": None}
    ]
    api_shape = {
        "object": "list",
        "data": [{"object": "embedding", "embedding": [1.0], "index": 0, "text": None}],
        "model": "voyage-4-lite",
        "usage": {"total_tokens": 1},
    }
    assert normalize_embedding_body(api_shape, multimodal=False) is api_shape
    assert (
        strip_unknown_top_level_keys(api_shape, ("object", "data", "model", "usage")) is api_shape
    )
    assert normalize_embedding_body("not json", multimodal=False) == "not json"


def test_text_only_usage_is_not_backfilled_for_text_models():
    body = {"data": [], "usage": {"total_tokens": 1}}
    assert normalize_embedding_body(body, multimodal=False) is body
