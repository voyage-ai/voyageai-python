"""Without botocore, ``import voyageai`` and client construction work, and the
first SageMaker call raises the curated ImportError. Mirrors the TypeScript
``aws-deps-missing.test.ts``."""

import subprocess
import sys
import textwrap

import pytest
import voyageai


def test_import_voyageai_never_imports_botocore():
    code = textwrap.dedent(
        """
        import sys
        import voyageai
        from voyageai.cloud import SageMakerProvider
        voyageai.SageMakerClient(region="us-east-1")
        assert "botocore" not in sys.modules, "botocore was imported"
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_first_sagemaker_call_raises_the_curated_import_error(monkeypatch, http):
    for name in [m for m in sys.modules if m == "botocore" or m.startswith("botocore.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "botocore", None)  # makes `import botocore` fail
    monkeypatch.setenv("VOYAGE_CLOUD_PROVIDER", "aws")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    client = voyageai.Client(api_key="pa-key")  # construction works

    with pytest.raises(ImportError, match=r'pip install "voyageai\[aws\]"'):
        client.embed(["x"], model="voyage-4-lite")
    assert http.requests == []  # never downgraded to a Voyage API fallback
