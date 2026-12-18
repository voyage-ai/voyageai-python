"""AWS Marketplace ProductId -> canonical Voyage model name.

Discovery identifies the model behind a SageMaker endpoint from the model
package's ``InferenceSpecification.Containers[0].ProductId``. That ProductId is
STABLE across model-server releases, unlike the model-package ARN (whose name and
version segment change on every release), which makes it the reliable signal.

This table is generated from the canonical Marketplace listing config and changes
only when a NEW product is listed -- not on a new version of an existing product.
Request a regenerated file from the SDK maintainers when new models are listed.

Endpoints whose ProductId is absent (self-built packages) or not in this table
(e.g. private/internal listings) are not identified by discovery; use an explicit
``endpoint_map`` or the ``voyageai:model`` tag for those.

Longer term the serving container will report its own identity via
the ``X-Amzn-SageMaker-Custom-Attributes`` response header, which removes this
table and the ``sagemaker:DescribeModelPackage`` permission entirely.
"""

# ProductId -> model name a caller passes to embed()/rerank()/etc.
# Full canonical listing provided by the SDK maintainers (2026-08-06).
PRODUCT_MAP = {
    "prod-y4kaj66a6dlao": "voyage-4-lite",
    "prod-ell6n53ftqwx4": "voyage-context-4",
    "prod-h4lc2pvzlthkk": "voyage-4",
    "prod-65lrxd7oba7sa": "voyage-context-3",
    "prod-tzspioupwl2d2": "voyage-4-large",
    "prod-ujpah6ilhroas": "voyage-multimodal-3.5",
    "prod-rmhofaqmrd4qo": "voyage-3.5",
    "prod-mxpd3mkajgdda": "voyage-multimodal-3",
    "prod-i236v45nicsbq": "voyage-3.5-lite",
    "prod-chjskxbogjvnu": "rerank-2.5",
    "prod-sgxwknsij44ym": "voyage-3-large",
    "prod-yfgpu44y3vjbi": "rerank-2.5-lite",
    "prod-pszu5e2xl2sgy": "voyage-code-3",
}
