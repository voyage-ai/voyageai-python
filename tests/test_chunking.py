"""default_chunk_fn must return the same chunks as LangChain's splitter. No network."""

import random
import subprocess
import sys

import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter
from voyageai.chunking import SEPARATORS, default_chunk_fn

PIECES = [s for s in SEPARATORS if s] + [
    "a",
    "word",
    "Voyage AI",
    "\u6587\u7ae0",
    "\U0001f600",
    "\r\n",
    "\t",
]


def langchain_chunks(text, chunk_size):
    splitter = RecursiveCharacterTextSplitter(
        separators=SEPARATORS,
        keep_separator="end",
        strip_whitespace=False,
        chunk_size=chunk_size,
        chunk_overlap=0,
    )
    return [doc.page_content for doc in splitter.create_documents([text])]


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 40, 300, 2048])
def test_same_chunks_as_langchain(chunk_size):
    rng = random.Random(chunk_size)
    split = default_chunk_fn(chunk_size)
    texts = ["", " ", "\n\n", "no separators here".replace(" ", "")]
    texts += ["".join(rng.choices(PIECES, k=rng.randint(1, 400))) for _ in range(100)]
    for text in texts:
        chunks = split(text)
        assert chunks == langchain_chunks(text, chunk_size)
        assert "".join(chunks) == text


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        default_chunk_fn(0)


def test_import_does_not_load_langchain():
    code = "import sys, voyageai; assert not any(m.startswith('langchain') for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
