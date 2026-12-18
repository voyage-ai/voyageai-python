from voyageai.api_resources import api_requestor
from voyageai.api_resources.response import VoyageResponse, convert_to_voyage_response


class APIResource(VoyageResponse):
    @classmethod
    def class_url(cls):
        if cls == APIResource:
            raise NotImplementedError(
                "APIResource is an abstract class. You should perform actions on its subclasses."
            )
        # Namespaces are separated in object names with periods (.) and in URLs
        # with forward slashes (/), so replace the former with the latter.
        base = cls.OBJECT_NAME.replace(".", "/")  # type: ignore
        return "/%s" % (base)

    @classmethod
    def __prepare_create_request(
        cls,
        api_key=None,
        base_url=None,
        **params,
    ):
        # A provider transport (voyageai.cloud) routes the call to another backend.
        transport = params.pop("transport", None)
        requestor = api_requestor.APIRequestor(
            api_key,
            base_url,
            transport=transport,
        )

        url = cls.class_url()
        headers = params.pop("headers", None)
        # X-Voyage-Model is required on every request and must match the body's model.
        model = params.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("A non-empty `model` string is required for every request.")
        # Copy so the per-request model never leaks into the client's shared headers.
        headers = {**(headers or {}), "X-Voyage-Model": model}

        return requestor, url, params, headers

    @classmethod
    def create(
        cls,
        api_key=None,
        request_id=None,
        request_timeout=None,
        **params,
    ):
        base_url = params.pop("base_url", None)
        requestor, url, params, headers = cls.__prepare_create_request(api_key, base_url, **params)

        response = requestor.request(
            "post",
            url,
            params=params,
            headers=headers,
            request_id=request_id,
            request_timeout=request_timeout,
        )

        obj = convert_to_voyage_response(response)
        return obj

    @classmethod
    async def acreate(
        cls,
        api_key=None,
        api_base=None,
        request_id=None,
        request_timeout=None,
        **params,
    ):
        base_url = params.pop("base_url", None)
        requestor, url, params, headers = cls.__prepare_create_request(api_key, base_url, **params)

        response = await requestor.arequest(
            "post",
            url,
            params=params,
            headers=headers,
            request_id=request_id,
            request_timeout=request_timeout,
        )

        obj = convert_to_voyage_response(response)
        return obj
