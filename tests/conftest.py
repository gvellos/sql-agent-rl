import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOY_DB = ROOT / "data/toy/databases/shop/shop.sqlite"
TOY_QUESTIONS = ROOT / "data/toy/questions.json"


@pytest.fixture(scope="session")
def toy_db() -> Path:
    if not TOY_DB.exists():
        pytest.skip("toy DB missing: run `python scripts/make_toy_db.py`")
    return TOY_DB
