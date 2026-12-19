import pandas as pd

from elt_bench_rl.compare import compare_tables, frames_identical


def df(**cols):
    return pd.DataFrame(cols)


def test_identical_tables_match_regardless_of_row_order():
    gold = df(id=[1, 2, 3], name=["a", "b", "c"])
    out = df(id=[3, 1, 2], name=["c", "a", "b"])
    r = compare_tables(gold, out, ["id"])
    assert r.match and r.column_score == 1.0


def test_extra_columns_allowed_missing_columns_not():
    gold = df(id=[1, 2], v=[10, 20])
    assert compare_tables(gold, df(id=[1, 2], v=[10, 20], extra=["x", "y"]), ["id"]).match
    r = compare_tables(gold, df(id=[1, 2]), ["id"])
    assert not r.match and r.missed == ["v"] and r.column_score == 0.5


def test_column_names_case_insensitive_and_text_trimmed():
    gold = df(ID=[1], Name=["Champaign"])
    assert compare_tables(gold, df(id=[1], name=[" champaign "]), ["id"]).match


def test_integer_columns_must_be_exact():
    gold = df(id=[1, 2], n=[100, 200])
    r = compare_tables(gold, df(id=[1, 2], n=[100, 201]), ["id"])
    assert not r.match and r.unmatched == ["n"]
    assert compare_tables(gold, df(id=[1, 2], n=[100.0, 200.0]), ["id"]).match


def test_fractional_columns_compare_at_shared_precision():
    gold = df(id=[1], x=["33.333333"])
    assert compare_tables(gold, df(id=[1], x=["33.33"]), ["id"]).match
    # One unit of the shared precision (0.1 here) is accepted, as in the benchmark.
    assert compare_tables(gold, df(id=[1], x=["33.4"]), ["id"]).match
    assert not compare_tables(gold, df(id=[1], x=["33.5"]), ["id"]).match


def test_nulls_must_line_up():
    gold = df(id=[1, 2], x=[1.5, None])
    assert compare_tables(gold, df(id=[1, 2], x=[1.5, None]), ["id"]).match
    assert not compare_tables(gold, df(id=[1, 2], x=[1.5, 0.0]), ["id"]).match


def test_row_count_mismatch_fails_every_column():
    gold = df(id=[1, 2], v=[1, 2])
    r = compare_tables(gold, df(id=[1, 2, 3], v=[1, 2, 3]), ["id"])
    assert not r.match and not r.row_count_ok and r.column_score == 0.0


def test_frames_identical():
    a = df(id=[1, 2], v=[1.0, None])
    assert frames_identical(a, df(id=[2, 1], v=[None, 1.0]), ["id"])
    assert not frames_identical(a, df(id=[1, 2], v=[1.0, 2.0]), ["id"])
