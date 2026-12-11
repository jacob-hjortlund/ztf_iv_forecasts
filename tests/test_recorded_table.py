"""Every column the report table had at commit 6d29f97 keeps its name, its place and its values.

``data/table_6d29f97.json`` holds the table that ``data/record_table.py`` built at that commit from its
synthetic samples, slices, seed, realisations and chunk size; the current code must reproduce every one
of its columns exactly, value for value (NaN where it was NaN), in the same place in the column order.
Columns added since come after them.
"""

import json
import math
import runpy
from pathlib import Path

from ztf_iv_forecasts.report import build_table

DATA = Path(__file__).parent / "data"
RECORD = json.loads((DATA / "table_6d29f97.json").read_text())


def _same(got, recorded) -> bool:
    """The same value of the same type, NaN equal to NaN, element by element for a list."""
    if isinstance(recorded, list):
        return isinstance(got, list) and len(got) == len(recorded) and all(map(_same, got, recorded))
    if type(got) is not type(recorded):
        return False
    return got == recorded or (isinstance(got, float) and math.isnan(got) and math.isnan(recorded))


def test_every_column_of_the_table_at_6d29f97_keeps_its_place_and_its_values():
    script = runpy.run_path(str(DATA / "record_table.py"))
    assert RECORD["build_table"] == script["BUILD"]
    table = build_table(script["samples"](), script["SLICES"], **script["BUILD"])
    columns = RECORD["columns"]
    assert list(table.columns[:len(columns)]) == columns
    assert len(table) == len(RECORD["rows"]) == 24
    plain = script["plain"]
    for j, name in enumerate(columns):
        got = [plain(v) for v in table[name]]
        recorded = [row[j] for row in RECORD["rows"]]
        mismatched = [i for i, (a, b) in enumerate(zip(got, recorded)) if not _same(a, b)]
        assert not mismatched, f"{name}: rows {mismatched} differ from the record"
