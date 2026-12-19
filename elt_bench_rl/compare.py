"""Table comparison used to grade data models.

The comparison rules follow the ELT-Bench stage-2 evaluator
(``evaluation/eva_stage2.py`` in uiuc-kang-lab/ELT-Bench, CC BY-SA 4.0):

* both tables are read as strings, then re-sorted by the model's unique key
  (with every other column as a tie-breaker) so row order does not matter;
* every gold column must exist in the output (case-insensitive); extra output
  columns are allowed;
* numeric columns use the "typed" rule: integer gold columns must match
  exactly, fractional columns must agree to the precision both sides share;
* text columns are compared case-insensitively after stripping whitespace.

On top of the benchmark's pass/fail verdict we also return the per-column
result, which the reward uses for partial credit.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd


@dataclass
class TableComparison:
    match: bool
    matched: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    row_count_ok: bool = True

    @property
    def column_score(self) -> float:
        total = len(self.matched) + len(self.unmatched) + len(self.missed)
        return len(self.matched) / total if total else 0.0


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip a frame through CSV so it is all strings, like the benchmark does.

    Fetching from a warehouse gives Decimals, numpy ints, timestamps, ... whose
    string forms depend on the driver. Writing the frame out and reading it back
    with ``dtype=str`` gives both sides of the comparison the same treatment.
    """
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    if not buf.getvalue().strip():
        return pd.DataFrame()
    return pd.read_csv(buf, dtype=str, keep_default_na=True)


# ---------------------------------------------------------------------------
# Row ordering
# ---------------------------------------------------------------------------


def _sort_series_key(col: pd.Series) -> pd.Series:
    num = pd.to_numeric(col, errors="coerce")
    n_non_null = col.notna().sum()
    if n_non_null > 0 and int(num.notna().sum()) == int(n_non_null):
        return num
    return col.astype("string").str.strip().str.lower()


def sort_by_keys(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Sort by the unique key columns, then by every remaining column."""
    if df.empty:
        return df.reset_index(drop=True)
    lower = {c.lower(): c for c in df.columns}
    resolved: list[str] = []
    for k in keys:
        actual = lower.get(k.lower())
        if actual is not None and actual not in resolved:
            resolved.append(actual)
    ordered = resolved + [c for c in df.columns if c not in resolved]
    aux = pd.DataFrame({c: _sort_series_key(df[c]) for c in ordered})
    order = aux.sort_values(by=ordered, kind="mergesort", na_position="last").index
    return df.loc[order].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Column comparison
# ---------------------------------------------------------------------------

_INT_LITERAL = re.compile(r"[-+]?\d+(\.0*)?")


def _to_numeric_if_possible(s: pd.Series) -> pd.Series:
    coerced = pd.to_numeric(s, errors="coerce")
    if coerced.isna().sum() == s.isna().sum():
        return coerced
    return s


def _text_match(v1: pd.Series, v2: pd.Series) -> bool:
    for a, b in zip(v1, v2, strict=True):
        a_na, b_na = pd.isna(a), pd.isna(b)
        if a_na and b_na:
            continue
        if a_na or b_na:
            return False
        if str(a).strip().lower() != str(b).strip().lower():
            return False
    return True


def _decimals(v: str) -> int:
    try:
        e = Decimal(v.strip()).normalize().as_tuple().exponent
    except (InvalidOperation, ValueError):
        return 0
    return max(0, -e) if isinstance(e, int) else 0


def _column_decimals(s: pd.Series) -> int:
    s = s.dropna().astype(str).str.strip()
    if s.empty:
        return 0
    plain = s.str.fullmatch(r"[-+]?\d*\.?\d*")
    frac = s[plain].map(lambda v: len(v.split(".", 1)[1].rstrip("0")) if "." in v else 0)
    m = int(frac.max()) if len(frac) else 0
    for v in s[~plain].unique():
        m = max(m, _decimals(v))
    return m


def columns_match(
    gold: pd.Series,
    out: pd.Series,
    rtol: float = 1e-2,
    atol: float = 1e-9,
    noise: float = 1e-9,
    min_decimals: int = 1,
) -> bool:
    """Type-aware comparison of one gold column against one output column."""
    if len(gold) != len(out):
        return False
    gold = gold.reset_index(drop=True)
    out = out.reset_index(drop=True)
    n1, n2 = _to_numeric_if_possible(gold), _to_numeric_if_possible(out)
    if not (pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2)):
        return _text_match(gold, out)

    a, b = n1.to_numpy(dtype=float), n2.to_numpy(dtype=float)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if np.any(nan_a != nan_b):
        return False
    keep = ~nan_a
    a, b = a[keep], b[keep]
    if not np.all(np.isclose(a, b, rtol=rtol, atol=atol)):
        return False
    diff = np.abs(a - b)

    if _column_decimals(gold) == 0:
        ok = (diff <= atol + noise * np.abs(b)) & (diff < 0.5)
        gs = gold[keep].astype(str).str.strip().to_numpy()
        os_ = out[keep].astype(str).str.strip().to_numpy()
        # Beyond 2**53 doubles cannot hold every integer, so compare the literals.
        for i in np.where((np.abs(a) >= 2**53) | (np.abs(b) >= 2**53))[0]:
            if _INT_LITERAL.fullmatch(gs[i]) and _INT_LITERAL.fullmatch(os_[i]):
                ok[i] = Decimal(gs[i]) == Decimal(os_[i])
            elif _INT_LITERAL.fullmatch(gs[i]):
                ok[i] = a[i] == b[i]
            else:
                ok[i] = diff[i] <= atol + noise * abs(b[i])
        return bool(np.all(ok))

    places = max(min(_column_decimals(gold), _column_decimals(out)), min_decimals)
    return bool(np.all(diff <= 10.0**-places * 1.000001 + atol + noise * np.abs(b)))


def compare_tables(gold: pd.DataFrame, out: pd.DataFrame, keys: list[str]) -> TableComparison:
    """Compare an output table with the gold table. Both are normalized and sorted here."""
    gold = sort_by_keys(normalize_frame(gold), keys)
    out = sort_by_keys(normalize_frame(out), keys)
    result = TableComparison(match=False, row_count_ok=len(gold) == len(out))
    out_cols = {c.lower(): c for c in out.columns}
    for gold_col in gold.columns:
        actual = out_cols.get(gold_col.lower())
        if actual is None:
            result.missed.append(gold_col)
        elif columns_match(gold[gold_col], out[actual]):
            result.matched.append(gold_col)
        else:
            result.unmatched.append(gold_col)
    result.match = bool(gold.columns.size) and not result.unmatched and not result.missed
    return result


def frames_identical(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> bool:
    """True if two outputs of the same model hold exactly the same values."""
    a = sort_by_keys(normalize_frame(a), keys)
    b = sort_by_keys(normalize_frame(b), keys)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    return bool(a.fillna("<NULL>").equals(b.fillna("<NULL>")))
