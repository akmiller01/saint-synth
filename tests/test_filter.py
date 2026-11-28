"""Filter/validation tests."""
import pandas as pd

from saint_synth.filter import (
    validate_rows, leakage_filter, trim, write_csv, parse_line,
)


def _df():
    return pd.DataFrame({
        "name": ["Alpha, KS", "Beta, KS"],
        "value": [10.5, 20.5],
    })


def test_parse_line_valid():
    cells = parse_line("Alpha,KS,10.5")
    assert cells == ["Alpha", "KS", "10.5"]


def test_parse_line_invalid():
    assert parse_line("") is None


def test_validate_rows_counts():
    df = _df()
    lines = ['"Alpha, KS",10.5', '"Broken,, Row",xxx', '"Gamma, KS",12.0,extra']
    valid, report = validate_rows(lines, df)
    assert report["total"] == 3
    assert report["valid"] == 1
    assert report["mismatch"] == 1
    assert report["type_fail"] == 1


def test_validate_rejects_empty_string_cell():
    df = _df()
    valid, report = validate_rows(['"",10.5'], df)
    assert report["valid"] == 0


def test_leakage_exact_row_dropped():
    df = _df()
    rows = [
        ["Alpha, KS", "10.5"],   # exact row match -> dropped
        ["Gamma, KS", "30.5"],   # novel -> kept
        ["Alpha, KS", "99.9"],   # same name -> string-value leak -> dropped
    ]
    kept, report = leakage_filter(rows, df, exact_row_match=True, string_value_match=True)
    assert report["exact_match_dropped"] == 1
    assert report["string_value_leak_dropped"] == 1
    assert kept == [["Gamma, KS", "30.5"]]


def test_leakage_string_value_disabled():
    df = _df()
    rows = [["Alpha, KS", "99.9"]]
    kept, report = leakage_filter(rows, df, exact_row_match=True, string_value_match=False)
    assert report["string_value_leak_dropped"] == 0
    assert kept == [["Alpha, KS", "99.9"]]


def test_trim_deterministic_and_sized():
    import random
    rows = [[f"name{i}", str(i)] for i in range(10)]
    a = trim(rows, 4, seed=1)
    b = trim(rows, 4, seed=1)
    c = trim(rows, 4, seed=2)
    assert a == b
    assert len(a) == 4
    assert a != c  # different seed -> different sample (extremely likely)


def test_write_csv_roundtrip(tmp_path):
    df = _df()
    path = tmp_path / "out.csv"
    write_csv([["Gamma, KS", "30.5"]], df.columns, str(path))
    loaded = pd.read_csv(path)
    assert list(loaded.columns) == list(df.columns)
    assert loaded.iloc[0]["name"] == "Gamma, KS"
