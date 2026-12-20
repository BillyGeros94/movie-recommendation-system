"""Film titles and years in the browser app's film list (web/model/meta.json)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from export_web import nice  # noqa: E402


@pytest.mark.parametrize("raw, expected", [
    ("Matrix, The (1999)", ("The Matrix", "1999")),
    ("Boot, Das (Boat, The) (1981)", ("Das Boot", "1981")),
    ("Avventura, L' (Adventure, The) (1960)", ("L'Avventura", "1960")),
    ("Play It Again, Sam (1972)", ("Play It Again, Sam", "1972")),
    ("Babies (B\u00e9b\u00e9(s)) (2010)", ("Babies", "2010")),
])
def test_titles_read_as_people_write_them(raw, expected):
    assert nice(raw) == expected


def test_every_film_has_a_title_and_a_year():
    films = json.loads((ROOT / "web" / "model" / "meta.json").read_text(encoding="utf-8"))["films"]
    assert [f for f in films if not f[1].strip() or not f[2].isdigit()] == []
