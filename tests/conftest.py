import pytest
from pathlib import Path
import tempfile
import os


@pytest.fixture(autouse=True)
def tmp_data_dirs(tmp_path, monkeypatch):
    """Redirect data paths to a temp dir for all tests."""
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    monkeypatch.setenv("DATA_RAW_PATH", str(raw))
    monkeypatch.setenv("DATA_PROCESSED_PATH", str(processed))
    return {"raw": raw, "processed": processed}
