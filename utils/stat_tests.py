"""
utils/stat_tests.py — statistical tests computed from the data.

The language model never supplies a number here. It may only pick a test from
``TESTS`` and name the columns to feed it (see ``AnalysisAgent``); this module
checks that request against the dataset, computes the result with scipy, and
words the interpretation from the computed values.

A request that cannot be honoured raises ``StatisticsError``. It is reported as
a test that was *not run*: it never becomes a result with a placeholder p-value.

All tests are two-sided and treat each row as an independent observation.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from models.hypothesis import StatisticalResult

logger = logging.getLogger(__name__)

# Beyond this many levels a "categorical" column is almost certainly an
# identifier or a continuous measurement, not a factor.
MAX_LEVELS = 20
CORRECTIONS = ("none", "bonferroni", "holm", "fdr")


class StatisticsError(ValueError):
    """The requested test cannot be computed on this dataset."""


@dataclass
class TestRequest:
    """A test to run: which one, on which columns."""
    __test__ = False  # not a pytest class, despite the name

    test: str
    columns: list[str] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Read a CSV/TSV, including the ``;`` + decimal-comma European flavour.

    Raises ``StatisticsError`` when the file cannot be parsed as a table.
    """
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding) as f:
                header = f.readline()
                f.read()  # surface decoding errors past the first line too
            break
        except UnicodeDecodeError:
            continue
    else:
        raise StatisticsError("The file is neither UTF-8 nor Windows-1252 text.")

    sep = max((",", ";", "\t"), key=header.count)
    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding)
        if sep != ",":
            # Keep whichever decimal mark makes more columns numeric.
            comma = pd.read_csv(path, sep=sep, encoding=encoding, decimal=",")
            if _count_numeric(comma) > _count_numeric(df):
                df = comma
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise StatisticsError(f"The file could not be read as a table: {exc}") from exc

    df.columns = pd.Index([str(c).strip() for c in df.columns])
    if df.empty:
        raise StatisticsError("The file contains no data rows.")
    if df.columns.duplicated().any():
        raise StatisticsError("Two columns have the same name.")
    return df


def _count_numeric(df: pd.DataFrame) -> int:
    return len(df.select_dtypes("number").columns)


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _select(df: pd.DataFrame, request: TestRequest) -> tuple[pd.DataFrame, list[str]]:
    """The two requested columns without incomplete rows, plus any warning."""
    if len(request.columns) != 2:
        raise StatisticsError("exactly two columns are required")
    missing = [c for c in request.columns if c not in df.columns]
    if missing:
        raise StatisticsError(f"column(s) not in the file: {', '.join(missing)}")
    if request.columns[0] == request.columns[1]:
        raise StatisticsError("the two columns must be different")
    data = df[request.columns].replace([np.inf, -np.inf], np.nan).dropna()
    dropped = len(df) - len(data)
    notes = [f"{dropped} row(s) with a missing value were ignored."] if dropped else []
    return data, notes


def _numbers(data: pd.DataFrame, column: str) -> np.ndarray:
    if not is_numeric(data[column]):
        raise StatisticsError(f"column '{column}' is not entirely numeric")
    return data[column].to_numpy(dtype=float)


def _groups(data: pd.DataFrame, request: TestRequest, *, two: bool) -> dict[str, np.ndarray]:
    """Split the outcome (first column) by the levels of the second column."""
    outcome, factor = request.columns
    values = _numbers(data, outcome)
    labels = data[factor].astype(str).to_numpy()
    levels = list(dict.fromkeys(labels))
    if request.groups:
        unknown = [g for g in request.groups if g not in levels]
        if unknown:
            raise StatisticsError(f"group(s) not found in '{factor}': {', '.join(unknown)}")
        levels = list(dict.fromkeys(request.groups))
    if two and len(levels) != 2:
        raise StatisticsError(f"'{factor}' has {len(levels)} group(s), this test compares exactly 2")
    if not two and not 3 <= len(levels) <= MAX_LEVELS:
        raise StatisticsError(
            f"'{factor}' has {len(levels)} group(s), this test needs 3 to {MAX_LEVELS}")
    groups = {level: values[labels == level] for level in levels}
    small = [level for level, v in groups.items() if v.size < 2]
    if small:
        raise StatisticsError(f"fewer than 2 observations in group(s): {', '.join(small[:5])}")
    return groups


def _pairs(data: pd.DataFrame, request: TestRequest) -> tuple[np.ndarray, np.ndarray]:
    a, b = (_numbers(data, c) for c in request.columns)
    if a.size < 3:
        raise StatisticsError(f"only {a.size} complete row(s), at least 3 are needed")
    return a, b


def _constant(values: np.ndarray) -> bool:
    return bool(np.ptp(values) <= 1e-12 * max(1.0, float(np.abs(values).max())))


def _normality_warning(samples: dict[str, np.ndarray], alternative: str) -> list[str]:
    """Flag visibly non-normal small samples, where t/F tests are fragile."""
    odd = [name for name, v in samples.items()
           if 3 <= v.size < 30 and not _constant(v) and stats.shapiro(v).pvalue < 0.05]
    if not odd:
        return []
    return [f"Small sample that looks non-normal ({', '.join(odd)}): {alternative} is safer."]


# ---------------------------------------------------------------------------
# Tests — each returns the fields of a StatisticalResult
# ---------------------------------------------------------------------------

def _welch_t(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    groups = _groups(data, request, two=True)
    (la, a), (lb, b) = groups.items()
    if _constant(a) and _constant(b):
        raise StatisticsError("neither group varies, a t-test is undefined")
    res = stats.ttest_ind(a, b, equal_var=False)
    ci = res.confidence_interval(1 - alpha)
    return {
        "statistic_name": "t", "statistic_value": res.statistic, "p_value": res.pvalue,
        "n": a.size + b.size,
        "effect_name": f"mean difference ({la} - {lb})", "effect_size": a.mean() - b.mean(),
        "ci_low": ci.low, "ci_high": ci.high,
        "summary": f"Mean {_fmt(a.mean())} in {la} (n={a.size}) and {_fmt(b.mean())} in {lb} (n={b.size}).",
        "warnings": _normality_warning(groups, "mann_whitney"),
    }


def _mann_whitney(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    groups = _groups(data, request, two=True)
    (la, a), (lb, b) = groups.items()
    if _constant(np.concatenate([a, b])):
        raise StatisticsError("all values are identical")
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "statistic_name": "U", "statistic_value": res.statistic, "p_value": res.pvalue,
        "n": a.size + b.size,
        "effect_name": f"rank-biserial correlation ({la} vs {lb})",
        "effect_size": 2 * res.statistic / (a.size * b.size) - 1,
        "summary": f"Median {_fmt(np.median(a))} in {la} (n={a.size}) and "
                   f"{_fmt(np.median(b))} in {lb} (n={b.size}).",
    }


def _paired_t(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    a, b = _pairs(data, request)
    diff = a - b
    if _constant(diff):
        raise StatisticsError("the paired differences do not vary, a t-test is undefined")
    res = stats.ttest_rel(a, b)
    ci = res.confidence_interval(1 - alpha)
    ca, cb = request.columns
    return {
        "statistic_name": "t", "statistic_value": res.statistic, "p_value": res.pvalue, "n": a.size,
        "effect_name": f"mean paired difference ({ca} - {cb})", "effect_size": diff.mean(),
        "ci_low": ci.low, "ci_high": ci.high,
        "summary": f"Mean {_fmt(a.mean())} for {ca} and {_fmt(b.mean())} for {cb} over {a.size} pairs.",
        "warnings": _normality_warning({"paired differences": diff}, "wilcoxon"),
    }


def _wilcoxon(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    a, b = _pairs(data, request)
    diff = a - b
    nonzero = diff[diff != 0]
    if nonzero.size == 0:
        raise StatisticsError("the two columns are identical")
    res = stats.wilcoxon(a, b)
    ranks = stats.rankdata(np.abs(nonzero))
    ca, cb = request.columns
    return {
        "statistic_name": "W", "statistic_value": res.statistic, "p_value": res.pvalue, "n": a.size,
        "effect_name": f"matched-pairs rank-biserial correlation ({ca} vs {cb})",
        "effect_size": float((np.sign(nonzero) * ranks).sum() / ranks.sum()),
        "summary": f"Median {_fmt(np.median(a))} for {ca} and {_fmt(np.median(b))} for {cb} "
                   f"over {a.size} pairs.",
    }


def _anova(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    groups = _groups(data, request, two=False)
    if any(_constant(v) for v in groups.values()):
        raise StatisticsError("a group does not vary, Welch's ANOVA is undefined")
    res = stats.f_oneway(*groups.values(), equal_var=False)
    pooled = np.concatenate(list(groups.values()))
    between = sum(v.size * (v.mean() - pooled.mean()) ** 2 for v in groups.values())
    means = ", ".join(f"{k} {_fmt(v.mean())} (n={v.size})" for k, v in groups.items())
    return {
        "statistic_name": "F", "statistic_value": res.statistic, "p_value": res.pvalue,
        "n": pooled.size,
        "effect_name": "eta squared", "effect_size": between / ((pooled - pooled.mean()) ** 2).sum(),
        "summary": f"Group means: {means}.",
        "warnings": _normality_warning(groups, "kruskal"),
    }


def _kruskal(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    groups = _groups(data, request, two=False)
    n = sum(v.size for v in groups.values())
    if _constant(np.concatenate(list(groups.values()))):
        raise StatisticsError("all values are identical")
    res = stats.kruskal(*groups.values())
    medians = ", ".join(f"{k} {_fmt(np.median(v))} (n={v.size})" for k, v in groups.items())
    small = min(v.size for v in groups.values()) < 5
    return {
        "statistic_name": "H", "statistic_value": res.statistic, "p_value": res.pvalue, "n": n,
        "effect_name": "epsilon squared", "effect_size": res.statistic / (n - 1),
        "summary": f"Group medians: {medians}.",
        "warnings": ["A group has fewer than 5 observations: the p-value is approximate."] if small else [],
    }


def _correlation(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    a, b = _pairs(data, request)
    if _constant(a) or _constant(b):
        raise StatisticsError("a column does not vary, a correlation is undefined")
    ca, cb = request.columns
    out: dict[str, Any] = {"n": a.size, "summary": f"{ca} against {cb} over {a.size} rows."}
    if request.test == "pearson":
        res = stats.pearsonr(a, b)
        out |= {"statistic_name": "r", "effect_name": "Pearson correlation"}
        if a.size > 3:
            ci = res.confidence_interval(1 - alpha)
            out |= {"ci_low": ci.low, "ci_high": ci.high}
    else:
        res = stats.spearmanr(a, b)
        out |= {"statistic_name": "rho", "effect_name": "Spearman correlation"}
        if a.size < 10:
            out["warnings"] = ["Fewer than 10 rows: the p-value is approximate."]
    return out | {"statistic_value": res.statistic, "p_value": res.pvalue, "effect_size": res.statistic}


def _crosstab(data: pd.DataFrame, request: TestRequest) -> pd.DataFrame:
    table = pd.crosstab(data[request.columns[0]].astype(str), data[request.columns[1]].astype(str))
    if min(table.shape) < 2:
        raise StatisticsError("a column has a single category")
    if max(table.shape) > MAX_LEVELS:
        raise StatisticsError(f"a column has more than {MAX_LEVELS} categories")
    return table


def _chi2(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    table = _crosstab(data, request)
    n = int(table.to_numpy().sum())
    res = stats.chi2_contingency(table)  # Yates' correction on 2x2 tables
    raw = stats.chi2_contingency(table, correction=False).statistic
    low = bool((res.expected_freq < 5).any())
    return {
        "statistic_name": "chi2", "statistic_value": res.statistic, "p_value": res.pvalue, "n": n,
        "effect_name": "Cramer's V", "effect_size": math.sqrt(raw / (n * (min(table.shape) - 1))),
        "summary": f"{table.shape[0]}x{table.shape[1]} table, {n} rows.",
        "warnings": ["Some expected counts are below 5: the p-value is unreliable."] if low else [],
    }


def _fisher(data: pd.DataFrame, request: TestRequest, alpha: float) -> dict[str, Any]:
    table = _crosstab(data, request)
    if table.shape != (2, 2):
        raise StatisticsError("Fisher's exact test is limited to two categories per column")
    res = stats.fisher_exact(table)
    rows, cols = list(table.index), list(table.columns)
    return {
        "statistic_name": "odds ratio", "statistic_value": res.statistic, "p_value": res.pvalue,
        "n": int(table.to_numpy().sum()),
        "effect_name": f"odds ratio of {cols[0]} ({rows[0]} vs {rows[1]})", "effect_size": res.statistic,
        "summary": "; ".join(
            f"{r}: " + ", ".join(f"{table.loc[r, c]} {c}" for c in cols) for r in rows) + ".",
    }


# id -> (label, what the model is told about it, implementation)
TESTS: dict[str, tuple[str, str, Callable[[pd.DataFrame, TestRequest, float], dict[str, Any]]]] = {
    "welch_t": ("Welch's t-test", "[numeric outcome, group column]: means of 2 independent groups", _welch_t),
    "mann_whitney": ("Mann-Whitney U test", "[numeric outcome, group column]: 2 independent groups, rank-based",
                     _mann_whitney),
    "paired_t": ("Paired t-test", "[numeric, numeric]: two measurements of the same subject on each row",
                 _paired_t),
    "wilcoxon": ("Wilcoxon signed-rank test", "[numeric, numeric]: same as paired_t, rank-based", _wilcoxon),
    "anova": ("Welch's ANOVA", "[numeric outcome, group column]: means of 3 or more groups", _anova),
    "kruskal": ("Kruskal-Wallis test", "[numeric outcome, group column]: 3 or more groups, rank-based", _kruskal),
    "pearson": ("Pearson correlation", "[numeric, numeric]: linear association", _correlation),
    "spearman": ("Spearman correlation", "[numeric, numeric]: monotonic association", _correlation),
    "chi2": ("Chi-squared test of independence", "[categorical, categorical]: association", _chi2),
    "fisher": ("Fisher's exact test", "[categorical, categorical]: association, 2 categories each", _fisher),
}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _finite(value: Any) -> float | None:
    """A plain float, or None for what JSON cannot carry (NaN, infinity)."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def format_p(p: float) -> str:
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def run_test(df: pd.DataFrame, request: TestRequest, alpha: float = 0.05) -> StatisticalResult:
    """Compute one test, or raise ``StatisticsError`` saying why it cannot be."""
    if request.test not in TESTS:
        raise StatisticsError(f"unsupported test '{request.test}'")
    label, _, compute = TESTS[request.test]
    data, notes = _select(df, request)
    if data.empty:
        raise StatisticsError("no row has a value in both columns")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = compute(data, request, alpha)
    for warning in caught:
        logger.warning("%s on %s: %s", label, request.columns, warning.message)
    p = _finite(out["p_value"])
    if p is None:
        raise StatisticsError("the test is undefined on these values")
    return StatisticalResult(
        test_name=f"{label}: {request.columns[0]} / {request.columns[1]}",
        statistic_name=out["statistic_name"],
        statistic_value=_finite(out["statistic_value"]),
        p_value=p,
        p_adjusted=p,
        significant=p < alpha,
        alpha=alpha,
        columns=list(request.columns),
        n=int(out["n"]),
        effect_name=out["effect_name"],
        effect_size=_finite(out["effect_size"]),
        ci_low=_finite(out.get("ci_low")),
        ci_high=_finite(out.get("ci_high")),
        interpretation=out["summary"],
        warnings=notes + out.get("warnings", []),
    )


def adjust_p_values(p_values: list[float], method: str) -> list[float]:
    """Adjust a family of p-values for multiple comparisons."""
    if method not in CORRECTIONS:
        raise ValueError(f"unknown correction '{method}'")
    m = len(p_values)
    if method == "none" or m < 2:
        return list(p_values)
    if method == "bonferroni":
        return [min(1.0, p * m) for p in p_values]
    if method == "fdr":  # Benjamini-Hochberg
        return [float(p) for p in stats.false_discovery_control(p_values)]
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=p_values.__getitem__)):
        running = max(running, min(1.0, p_values[i] * (m - rank)))
        adjusted[i] = running
    return adjusted


def run_tests(
    df: pd.DataFrame, requests: list[TestRequest], alpha: float = 0.05, correction: str = "holm",
) -> tuple[list[StatisticalResult], list[str]]:
    """Compute a family of tests. Returns the results and why others did not run."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    results: list[StatisticalResult] = []
    skipped: list[str] = []
    for request in requests:
        try:
            results.append(run_test(df, request, alpha))
        except StatisticsError as exc:
            skipped.append(f"{request.test} on {', '.join(request.columns) or 'no column'}: {exc}")
    adjusted = adjust_p_values([r.p_value for r in results], correction)
    for result, p in zip(results, adjusted, strict=True):
        result.p_adjusted = p
        result.correction = correction if len(results) > 1 else "none"
        result.significant = p < alpha
    return results, skipped


def format_result(result: StatisticalResult) -> str:
    """One line with every computed value, for prompts and manuscripts."""
    parts = [f"n = {result.n}"]
    if result.statistic_value is not None:
        parts.append(f"{result.statistic_name} = {_fmt(result.statistic_value)}")
    parts.append(format_p(result.p_value))
    if result.correction != "none":
        parts.append(f"{result.correction}-adjusted {format_p(result.p_adjusted)}")
    if result.effect_size is not None and result.effect_name != result.statistic_name:
        effect = f"{result.effect_name} = {_fmt(result.effect_size)}"
        if result.ci_low is not None and result.ci_high is not None:
            effect += f", {100 * (1 - result.alpha):g}% CI [{_fmt(result.ci_low)}, {_fmt(result.ci_high)}]"
        parts.append(effect)
    verdict = "significant" if result.significant else "not significant"
    line = f"{result.test_name}: {'; '.join(parts)}; {verdict} at alpha = {result.alpha:g}. {result.interpretation}"
    return " ".join([line, *result.warnings])


__all__ = [
    "CORRECTIONS", "TESTS", "StatisticsError", "TestRequest", "adjust_p_values",
    "format_p", "format_result", "is_numeric", "load_dataset", "run_test", "run_tests",
]
