from pathlib import Path

import pytest

RAW = Path(__file__).resolve().parents[1] / "data/raw"


@pytest.mark.skipif(not (RAW / "ml-1m/ratings.dat").exists(), reason="raw data not downloaded")
def test_g1_ml1m_row_count():
    with open(RAW / "ml-1m/ratings.dat", "rb") as f:
        assert sum(1 for _ in f) == 1_000_209


@pytest.mark.skipif(not (RAW / "ml-100k/u.data").exists(), reason="raw data not downloaded")
def test_ml100k_row_count():
    with open(RAW / "ml-100k/u.data", "rb") as f:
        assert sum(1 for _ in f) == 100_000
