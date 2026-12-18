import base64
import functools
import io
import json
import time
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Set, Union

import PIL.Image
from huggingface_hub import hf_hub_download

import voyageai
from voyageai.cloud.deadline import RESOLUTION_TIMEOUT_MESSAGE, call_with_deadline
from voyageai.cloud.env_provider import environment_provider
from voyageai.cloud.providers import Provider, ProviderResolutionError, Transport
from voyageai.error import AuthenticationError, InvalidRequestError, Timeout
from voyageai.local.helpers import is_local_model
from voyageai.object import EmbeddingsObject, RerankingObject
from voyageai.object.contextualized_embeddings import ContextualizedEmbeddingsObject
from voyageai.object.multimodal_embeddings import (
    MultimodalEmbeddingsObject,
    MultimodalInputRequest,
    MultimodalInputSegmentImageBase64,
    MultimodalInputSegmentImageURL,
    MultimodalInputSegmentText,
    MultimodalInputSegmentVideoBase64,
    MultimodalInputSegmentVideoURL,
)
from voyageai.util import HF_ORG, default_api_key, get_default_base_url
from voyageai.video_utils import Video


def _package_version() -> str:
    """Return the installed SDK version, or "unknown" so header building never
    breaks a request."""
    try:
        from voyageai.version import VERSION
    except Exception:
        return "unknown"
    return VERSION or "unknown"


def _build_metadata_headers() -> Dict[str, str]:
    # SDK identity goes in User-Agent: voyageai-<lang>/<version>.
    return {"User-Agent": f"voyageai-python/{_package_version()}"}


def _get_client_config(
    model: str,
) -> dict:
    try:
        config_path = hf_hub_download(repo_id=f"{HF_ORG}/{model}", filename="client_config.json")
        with open(config_path, "r") as f:
            data_dict = json.load(f)
    except:
        warnings.warn(
            f"Failed to load the client config for `{model}`. Please ensure that it is a valid model name."
            f"Currently, only multimodal models are supported."
        )
        raise

    return data_dict


class _BaseClient(ABC):
    """Voyage AI Client

    Args:
        api_key (str): Your API key (optional for local models and provider calls).
        max_retries (int): Maximum number of retries if API call fails.
        timeout (float): Timeout in seconds.
        base_url (str): Base URL for the API endpoint.
        provider (voyageai.cloud.Provider): Keyword-only. A cloud provider (e.g.
            ``voyageai.cloud.SageMakerProvider``) that routes calls to another
            backend. Defaults to the provider named by ``VOYAGE_CLOUD_PROVIDER``,
            and without it every call goes to the Voyage API.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_retries: int = 0,
        timeout: Optional[float] = None,
        base_url: Optional[str] = None,
        *,
        provider: Optional[Provider] = None,
    ) -> None:
        # API key is optional - allow None for local-only usage
        try:
            self.api_key = api_key or default_api_key()
        except (AuthenticationError, OSError, UnicodeDecodeError):
            # No usable API key - that's OK for local models. A set-but-stale
            # VOYAGE_API_KEY_PATH is tolerated: default_api_key() opens it in
            # text mode, so a missing/unreadable file raises OSError and a
            # non-UTF-8 (e.g. binary) file raises UnicodeDecodeError. Both should
            # fall back to keyless rather than break construction.
            self.api_key = None

        self.max_retries = max_retries

        # Only set base_url if we have an API key
        if self.api_key:
            base_url = base_url or get_default_base_url(self.api_key)

        self._metadata_headers = _build_metadata_headers()
        self._timeout = timeout
        self._params = {
            "api_key": self.api_key,
            "request_timeout": timeout,
            "base_url": base_url,
            "headers": self._metadata_headers,
        }

        # A provider passed in code wins over VOYAGE_CLOUD_PROVIDER. Clients built
        # from the same environment share one provider instance.
        self._provider: Optional[Provider] = (
            provider if provider is not None else environment_provider()
        )
        # A provider chosen by the environment never falls back to the Voyage API.
        self._provider_from_environment = provider is None and self._provider is not None
        self._provider_fallback_warned: Set[str] = set()

    @property
    def provider(self) -> Optional[Provider]:
        """The cloud provider this client routes calls to, or ``None`` when every
        call goes to the Voyage API."""
        return self._provider

    @staticmethod
    def _validate_wrapper_field(field: str, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Wrapper {field} must be a string, got {type(value).__name__}.")
        # Checked before trimming, same rule as the TypeScript SDK: only printable
        # ASCII (control characters are a header-injection risk, non-ASCII fails at
        # request time), and "|" / "/" delimit the wrapper list.
        if any(not 0x20 <= ord(c) <= 0x7E for c in value) or set("|/") & set(value):
            raise ValueError(
                f"Wrapper {field} {value!r} contains invalid characters "
                "(only printable ASCII is allowed, and '|' / '/' are reserved)."
            )
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"Wrapper {field} must be a non-empty string.")
        return stripped

    def append_client_metadata(self, name: str, version: str) -> None:
        """Record an integration wrapper (e.g. a framework that embeds this
        client) in the X-Voyage-Wrapper header."""
        name = self._validate_wrapper_field("name", name)
        version = self._validate_wrapper_field("version", version)
        wrapper_value = f"{name}/{version}"
        current = self._metadata_headers.get("X-Voyage-Wrapper", "")
        existing = [w for w in current.split("|") if w] if current else []
        if wrapper_value not in existing:
            existing.append(wrapper_value)
            self._metadata_headers["X-Voyage-Wrapper"] = "|".join(existing)

    def _require_api_key(self) -> None:
        """Raise a clear error if no API key is configured.

        The client allows a missing key so local models can run without one, but
        every API-backed method must call this first. Otherwise a keyless call
        would do its input validation/chunking and then fail late and deep inside
        the request layer with a less actionable error.
        """
        if not self.api_key:
            raise AuthenticationError(
                "An API key is required for API-based models. "
                "Set your API key via the VOYAGE_API_KEY environment variable or "
                "pass it to the client (api_key=...)."
            )

    def _fallback_or_raise(self, model: str, error: ProviderResolutionError) -> None:
        """Decide what a provider resolution failure becomes.

        A provider chosen by ``VOYAGE_CLOUD_PROVIDER`` never falls back: the
        input must stay in the chosen cloud, and integrations that require an
        API key would otherwise send it to the hosted API (or fail with a
        misleading 401 for a placeholder key). A provider passed in code falls
        back to the Voyage API, warned once per model, when a Voyage API key is
        configured; without one the resolution error explains more than the
        fallback's missing-key error would.
        """
        if self._provider_from_environment or not self.api_key:
            raise error
        if model not in self._provider_fallback_warned:
            self._provider_fallback_warned.add(model)
            name = getattr(self._provider, "name", type(self._provider).__name__)
            warnings.warn(
                f"Model '{model}' could not be routed to provider '{name}' "
                f"({error.user_message}); falling back to the Voyage API.",
                stacklevel=4,
            )
        return None

    def _route(self, model: str) -> Optional[Transport]:
        """``None``: the Voyage API. A Transport: the provider. Raises when
        neither may serve the model. Local models never reach a provider."""
        if self._provider is None or is_local_model(model):
            return None
        provider = self._provider
        try:
            return call_with_deadline(lambda: provider.resolve(model), self._timeout)
        except ProviderResolutionError as e:
            return self._fallback_or_raise(model, e)

    def _call_params(self, transport: Optional[Transport], elapsed: float) -> Dict[str, Any]:
        """Request parameters for one call, after routing took ``elapsed`` seconds.

        Voyage API calls need an API key; provider calls need none and never
        receive it. Routing consumes the timeout budget of the request, as in
        the TypeScript SDK.
        """
        if transport is None:
            self._require_api_key()
        if self._provider is None:
            return self._params
        params = dict(self._params)
        if self._timeout is not None:
            remaining = self._timeout - elapsed
            if remaining <= 0:
                raise Timeout(RESOLUTION_TIMEOUT_MESSAGE)
            params["request_timeout"] = remaining
        if transport is not None:
            params.pop("api_key", None)
            params.pop("base_url", None)
            params["transport"] = transport
        return params

    def _prepare_call(self, model: str) -> Dict[str, Any]:
        """Route ``model`` and return the request parameters of the call. Runs
        before input validation, so a misrouted call fails early."""
        start = time.monotonic()
        transport = self._route(model)
        return self._call_params(transport, time.monotonic() - start)

    @abstractmethod
    def embed(
        self,
        texts: List[str],
        model: Optional[str] = None,
        input_type: Optional[str] = None,
        truncation: bool = True,
        output_dtype: Optional[str] = None,
        output_dimension: Optional[int] = None,
    ) -> EmbeddingsObject:
        pass

    @abstractmethod
    def contextualized_embed(
        self,
        inputs: Union[List[List[str]], List[str]],
        model: str,
        input_type: Optional[str] = None,
        output_dtype: Optional[str] = None,
        output_dimension: Optional[int] = None,
        chunk_fn: Optional[Callable[[str], List[str]]] = None,
        enable_auto_chunking: bool = False,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> ContextualizedEmbeddingsObject:
        pass

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[str],
        model: str,
        top_k: Optional[int] = None,
        truncation: bool = True,
    ) -> RerankingObject:
        pass

    @abstractmethod
    def multimodal_embed(
        self,
        inputs: Union[List[Dict], List[List[Union[str, PIL.Image.Image, Video]]]],
        model: str,
        input_type: Optional[str] = None,
        truncation: bool = True,
    ) -> MultimodalEmbeddingsObject:
        pass

    @functools.lru_cache()
    def tokenizer(self, model: str):
        try:
            from tokenizers import Tokenizer  # type: ignore
        except ImportError:
            raise ImportError(
                "The package `tokenizers` is not found. Please run `pip install tokenizers` "
                "to install the dependency."
            )

        try:
            tokenizer = Tokenizer.from_pretrained(f"{HF_ORG}/{model}")
            tokenizer.no_truncation()
        except:
            warnings.warn(
                f"Failed to load the tokenizer for `{model}`. Please ensure that it is a valid model name."
            )
            raise

        return tokenizer

    def tokenize(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[Any]:
        if model is None:
            warnings.warn(
                "Please specify the `model` when using the tokenizer. Voyage's older models use the same "
                "tokenizer, but new models may use different tokenizers. If `model` is not specified, "
                "the old tokenizer will be used and the results might be different. `model` will be a "
                "required argument in the future."
            )
            model = voyageai.VOYAGE_EMBED_DEFAULT_MODEL

        return self.tokenizer(model).encode_batch(texts)

    def count_tokens(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> int:
        tokenized = self.tokenize(texts, model)
        return sum([len(t) for t in tokenized])

    def count_usage(
        self,
        inputs: Union[List[Dict], List[List[Union[str, PIL.Image.Image, Video]]]],
        model: str,
    ) -> Dict[str, int]:
        """
        This method returns estimated usage metrics for the provided input.
        Currently, only multimodal models are supported. Image and video URL segments are not supported.

        Args:
            inputs (list): a list of inputs
            model (str): the name of the model to be used for inference

        Returns:
            a dict, with the following keys:
            - for multimodal models:
              - "text_tokens": the number of tokens represented by the text in the items in the input
              - "image_pixels": the number of pixels represented by the images in the items in the input
              - "video_pixels": the number of pixels represented by the videos in the items in the input
              - "total_tokens": the total number of tokens represented by the items in the input
        """
        client_config = _get_client_config(model)

        min_pixels = client_config["multimodal_image_pixels_min"]
        max_pixels = client_config["multimodal_image_pixels_max"]
        pixel_to_token_ratio = client_config["multimodal_image_to_tokens_ratio"]

        request = MultimodalInputRequest.from_user_inputs(
            inputs=inputs,
            model=model,
        )

        image_tokens, image_pixels, text_tokens = 0, 0, 0
        video_tokens, video_pixels = 0, 0

        for item in request.inputs:
            text_segments = ""

            for segment in item.content:
                if isinstance(segment, MultimodalInputSegmentImageURL):
                    raise InvalidRequestError("count_usage does not support image URL segments.")

                elif isinstance(segment, MultimodalInputSegmentVideoURL):
                    raise InvalidRequestError("count_usage does not support video URL segments.")

                elif isinstance(segment, MultimodalInputSegmentImageBase64):
                    try:
                        image_str = segment.image_base64.split(",")[1]
                        image_data = base64.b64decode(image_str)
                        image = PIL.Image.open(io.BytesIO(image_data))
                        this_image_pixels = max(
                            min_pixels, min(max_pixels, image.height * image.width)
                        )
                        image_pixels += this_image_pixels
                        image_tokens += this_image_pixels // pixel_to_token_ratio

                    except Exception as e:
                        raise InvalidRequestError(f"Unable to process base64 image: {e}")

                elif isinstance(segment, MultimodalInputSegmentVideoBase64):
                    try:
                        video_str = segment.video_base64.split(",")[1]
                        video_data = base64.b64decode(video_str)
                        video = Video.from_file(io.BytesIO(video_data), model=model, optimize=False)
                        video_pixels += video.num_pixels
                        video_tokens += video.estimated_num_tokens

                    except Exception as e:
                        raise InvalidRequestError(f"Unable to process base64 video: {e}")

                elif isinstance(segment, MultimodalInputSegmentText):
                    text_segments += segment.text

            text_tokens += self.count_tokens([text_segments], model)

        return {
            "text_tokens": text_tokens,
            "image_pixels": image_pixels,
            "video_pixels": video_pixels,
            "total_tokens": image_tokens + video_tokens + text_tokens,
        }
