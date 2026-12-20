from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def gguf_path() -> Path:
    override = os.environ.get("LUONNOTAR_TEST_GGUF")
    if override:
        p = Path(override)
    else:
        p = Path(__file__).resolve().parents[2] / "model-ded20b3bb3e9.gguf"
    if not p.is_file():
        pytest.skip(f"real Muse Glimmer GGUF not present at {p}; set LUONNOTAR_TEST_GGUF")
    return p


@pytest.fixture(scope="session")
def official_tokenizer_path() -> Path:
    override = os.environ.get("LUONNOTAR_TEST_OFFICIAL_TOKENIZER")
    if not override:
        pytest.skip("set LUONNOTAR_TEST_OFFICIAL_TOKENIZER to official tokenizer.json for comparator tests")
    p = Path(override)
    if not p.is_file():
        pytest.skip(f"official tokenizer.json not found at {p}")
    return p
