"""
agents/analysis.py — AnalysisAgent for data exploration and statistics.

Responsible for:
- Exploring datasets (CSV, manual upload)
- Connecting to public databases (GEO, ClinicalTrials.gov)
- Choosing statistical tests (computed by utils.stat_tests, never by the LLM)
- Generating visualizations
- Interpreting results against hypotheses
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from models.hypothesis import (
    AnalysisPlan,
    DatasetInfo,
    Hypothesis,
    StatisticalResult,
)
from utils.llm import get_llm_completion, parse_json_response
from utils.stat_tests import TESTS, TestRequest, format_result, is_numeric, load_dataset, run_tests

from .base import BaseAgent

logger = logging.getLogger(__name__)

MAX_TESTS = 5


class AnalysisAgent(BaseAgent):
    """Explores data and performs statistical analysis."""

    name = "Analysis"

    # ------------------------------------------------------------------
    # DATA LOADING & PUBLIC DBs
    # ------------------------------------------------------------------

    async def load_csv(self, file_path: str) -> DatasetInfo:
        """Loads a local CSV and extracts metadata."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"CSV not found: {file_path}")

        df = load_dataset(file_path)
        info = DatasetInfo(
            name=os.path.basename(file_path),
            source="upload",
            num_rows=len(df),
            num_columns=len(df.columns),
            column_names=list(df.columns),
            column_types={col: str(dtype) for col, dtype in df.dtypes.items()},
            description=f"CSV upload with {len(df)} rows."
        )
        return info

    async def fetch_public_database_info(self, query: str, db_type: str) -> list[DatasetInfo]:
        """
        Interacts with public databases (MOCK/STRUCTURE for GEO, ClinicalTrials, etc.)
        In a real scenario, this would use Bio.Entrez or specific APIs.
        """
        logger.info(f"Searching {db_type} for query: {query}")

        if not self.llm_client:
            return [DatasetInfo(name="Mock Result", source=db_type, description="LLM required for search")]

        prompt = f"""Search common research databases ({db_type}) for metadata related to: {query}.
Return a JSON list of 3 potential datasets with metadata.
Keys: "name", "source" (must be {db_type}), "source_url", "description", "num_rows_est", "relevance_score".
Return ONLY JSON."""

        try:
            response = await get_llm_completion(
                self.llm_client,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                json_mode=True,
            )
            data = parse_json_response(response.choices[0].message.content)
            if isinstance(data, dict):
                data = next(iter(data.values())) if isinstance(next(iter(data.values())), list) else [data]

            results = []
            for item in data:
                results.append(DatasetInfo(
                    name=item.get("name", "Unknown Dataset"),
                    source=item.get("source", db_type),
                    source_url=item.get("source_url", ""),
                    description=item.get("description", ""),
                    num_rows=item.get("num_rows_est", 0)
                ))
            return results
        except Exception as e:
            logger.error(f"Search in {db_type} failed: {e}")
            return []

    # ------------------------------------------------------------------
    # EXPLORATION & STATS
    # ------------------------------------------------------------------

    async def run_exploratory_analysis(self, df: pd.DataFrame) -> str:
        """Generates a summary of the dataset's distributions and anomalies."""
        summary = df.describe(include='all').to_string()
        nulls = df.isnull().sum().to_string()

        if not self.llm_client:
            return f"Summary Stats:\n{summary}\nMissing Values:\n{nulls}"

        prompt = f"""Analyze the following dataset summary stats and identify anomalies, interesting patterns, or data quality issues.
Summary Stats:
{summary}
Missing Values:
{nulls}

Provide a concise exploratory report."""

        try:
            response = await get_llm_completion(
                self.llm_client,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                json_mode=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error during exploration: {e}"

    async def choose_tests(
        self, df: pd.DataFrame, plan: AnalysisPlan, hypothesis: Hypothesis | None = None,
    ) -> list[TestRequest]:
        """Ask the LLM which tests to run on which columns.

        It sees column names, types and the labels of small categorical
        columns — never the measurements — and returns no number.
        """
        if not self.llm_client:
            return []

        catalogue = "\n".join(f"- {name}: columns {usage}" for name, (_, usage, _) in TESTS.items())
        columns = "\n".join(f"- {_describe_column(df[c])}" for c in df.columns)
        predictions = "; ".join(map(str, hypothesis.testable_predictions)) if hypothesis else ""

        prompt = f"""Choose the statistical tests that answer this analysis plan on the dataset below.
You only choose. The program computes the statistics, so do not return any statistic or p-value.

Plan: {plan.primary_analysis}
Mechanism: {hypothesis.mechanism if hypothesis else 'N/A'}
Predictions: {predictions or 'N/A'}
Tests planned in the protocol: {', '.join(map(str, plan.statistical_tests)) or 'none'}

Dataset ({len(df)} rows), columns:
{columns}

Available tests:
{catalogue}

Choose as few tests as possible (usually 1, at most {MAX_TESTS}), only ones that bear on the hypothesis.
Copy column names and group labels exactly. "groups" is optional and restricts a group column to those labels.
If no column can test the hypothesis, return an empty list.
Return ONLY JSON: {{"tests": [{{"test": "welch_t", "columns": ["outcome", "group"], "groups": []}}]}}"""

        response = await get_llm_completion(
            self.llm_client,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            json_mode=True,
        )
        return _parse_requests(parse_json_response(response.choices[0].message.content))

    async def run_statistical_tests(
        self, df: pd.DataFrame, plan: AnalysisPlan, hypothesis: Hypothesis | None = None,
    ) -> tuple[list[StatisticalResult], list[str]]:
        """Compute the tests chosen for this plan.

        Returns the computed results and the reasons why anything else was
        not run. When no test can be chosen there are no results.
        """
        if not self.llm_client:
            return [], ["No language model is configured to choose the tests."]
        try:
            requests = await self.choose_tests(df, plan, hypothesis)
        except Exception as e:
            logger.error(f"Choosing statistical tests failed: {e}")
            return [], ["The language model did not return a usable choice of tests."]
        if not requests:
            return [], ["The language model found no test of this hypothesis in these columns."]
        return run_tests(df, requests, plan.alpha_level, plan.corrections)

    async def interpret_results(self, results: list[StatisticalResult], hypothesis: Hypothesis) -> str:
        """Synthesizes statistical results into a conclusion about the hypothesis."""
        if not results:
            return "No statistical test was run, so these data say nothing about the hypothesis."
        if not self.llm_client:
            return "No LLM available for interpretation."

        results_str = "\n".join(f"- {format_result(r)}" for r in results)

        prompt = f"""Interpret the following statistical results in the context of the hypothesis.
Hypothesis: {hypothesis.title}
Mechanism: {hypothesis.mechanism}

Results, computed from the data:
{results_str}

Quote only the numbers above and never add another statistic. A non-significant result is not evidence
of no effect, and an association does not establish the mechanism.
Conclusion: Does the evidence support or refute the hypothesis? Be rigorous."""

        try:
            response = await get_llm_completion(
                self.llm_client,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                json_mode=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Interpretation failed: {e}"


def _describe_column(series: pd.Series) -> str:
    distinct = series.nunique()
    text = f"{series.name}: {'numeric' if is_numeric(series) else 'categorical'}, {distinct} distinct values"
    # Labels are needed to pick groups. Free text and identifiers are left out.
    if distinct <= 10 and (not is_numeric(series) or distinct <= 3):
        text += f" ({', '.join(map(str, series.dropna().unique()))})"
    missing = int(series.isna().sum())
    return text + (f", {missing} missing" if missing else "")


def _parse_requests(data: object) -> list[TestRequest]:
    """Keep test names, columns and groups; ignore anything else the LLM adds."""
    items = data.get("tests") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("expected a list of tests")
    requests: list[TestRequest] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        columns, groups = item.get("columns"), item.get("groups")
        request = TestRequest(
            test=str(item.get("test", "")),
            columns=[str(c) for c in columns] if isinstance(columns, list) else [],
            groups=[str(g) for g in groups] if isinstance(groups, list) else [],
        )
        if request not in requests:
            requests.append(request)
    return requests[:MAX_TESTS]


__all__ = ["AnalysisAgent"]
