"""Statistical results must come from the data, never from the language model."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from agents.analysis import AnalysisAgent
from agents.writing import WritingAgent
from co_scientist import CoScientist
from models.hypothesis import (
    AnalysisPlan,
    ExperimentalProtocol,
    Hypothesis,
    Manuscript,
    ManuscriptSection,
    ResearchGoal,
)
from utils.stat_tests import (
    TESTS,
    StatisticsError,
    TestRequest,
    adjust_p_values,
    format_result,
    load_dataset,
    run_test,
    run_tests,
)

# R's `sleep`: extra hours of sleep, 10 patients under two drugs.
DRUG1 = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]
DRUG2 = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
# R's `PlantGrowth`.
PLANTS = {
    "ctrl": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14],
    "trt1": [4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69],
    "trt2": [6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26],
}


@pytest.fixture
def sleep():
    return pd.DataFrame({"extra": DRUG1 + DRUG2, "drug": ["one"] * 10 + ["two"] * 10})


@pytest.fixture
def plants():
    return pd.DataFrame([(w, g) for g, ws in PLANTS.items() for w in ws], columns=["weight", "group"])


def table(a, b, c, d):
    rows = [("x", "yes")] * a + [("x", "no")] * b + [("y", "yes")] * c + [("y", "no")] * d
    return pd.DataFrame(rows, columns=["arm", "outcome"])


class TestAgainstPublishedValues:
    """Expected values are those printed by R for the same data."""

    def test_welch_t(self, sleep):
        r = run_test(sleep, TestRequest("welch_t", ["extra", "drug"]))
        assert r.statistic_value == pytest.approx(-1.8608, abs=1e-4)
        assert r.p_value == pytest.approx(0.07939, abs=1e-5)
        assert (r.ci_low, r.ci_high) == pytest.approx((-3.3654832, 0.2054832), abs=1e-6)
        assert r.effect_size == pytest.approx(-1.58)
        assert (r.n, r.significant) == (20, False)

    def test_paired_t(self):
        df = pd.DataFrame({"a": DRUG1, "b": DRUG2})
        r = run_test(df, TestRequest("paired_t", ["a", "b"]))
        assert r.statistic_value == pytest.approx(-4.0621, abs=1e-4)
        assert r.p_value == pytest.approx(0.002833, abs=1e-6)
        assert (r.ci_low, r.ci_high) == pytest.approx((-2.4598858, -0.7001142), abs=1e-6)
        assert r.significant is True

    def test_welch_anova(self, plants):
        r = run_test(plants, TestRequest("anova", ["weight", "group"]))
        assert r.statistic_value == pytest.approx(5.181, abs=1e-3)
        assert r.p_value == pytest.approx(0.01739, abs=1e-5)
        # 3.76634 / (3.76634 + 10.49209), from the usual ANOVA table
        assert r.effect_size == pytest.approx(0.26415, abs=1e-4)

    def test_kruskal(self, plants):
        r = run_test(plants, TestRequest("kruskal", ["weight", "group"]))
        assert r.statistic_value == pytest.approx(7.9882, abs=1e-4)
        assert r.p_value == pytest.approx(0.01842, abs=1e-5)

    def test_fisher_tea_tasting(self):
        r = run_test(table(3, 1, 1, 3), TestRequest("fisher", ["arm", "outcome"]))
        assert r.p_value == pytest.approx(0.4857, abs=1e-4)
        assert r.effect_name == "odds ratio of no (x vs y)"
        assert r.effect_size == pytest.approx(1 / 9)


class TestByHand:
    def test_mann_whitney_full_separation(self):
        df = pd.DataFrame({"v": [1, 2, 3, 4, 5, 6], "g": list("aaabbb")})
        r = run_test(df, TestRequest("mann_whitney", ["v", "g"]))
        assert r.p_value == pytest.approx(2 / 20)  # 2 extreme splits out of C(6, 3)
        assert r.effect_size == pytest.approx(-1.0)

    def test_wilcoxon_all_same_sign(self):
        df = pd.DataFrame({"a": [2, 4, 6, 8, 10], "b": [1, 2, 3, 4, 5]})
        r = run_test(df, TestRequest("wilcoxon", ["a", "b"]))
        assert r.p_value == pytest.approx(2 / 2 ** 5)
        assert r.effect_size == pytest.approx(1.0)

    def test_correlations(self):
        x = np.arange(1, 11)
        df = pd.DataFrame({"x": x, "y": x ** 3})
        assert run_test(df, TestRequest("spearman", ["x", "y"])).effect_size == pytest.approx(1.0)
        assert run_test(df, TestRequest("pearson", ["x", "y"])).effect_size == pytest.approx(
            np.corrcoef(x, x ** 3)[0, 1])

    def test_chi2(self):
        r = run_test(table(30, 10, 10, 30), TestRequest("chi2", ["arm", "outcome"]))
        assert r.statistic_value == pytest.approx(4 * (10 - 0.5) ** 2 / 20)  # Yates
        assert r.effect_size == pytest.approx(0.5)

    def test_corrections(self):
        p = [0.01, 0.04, 0.03, 0.005]
        assert adjust_p_values(p, "none") == p
        assert adjust_p_values(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.02])
        assert adjust_p_values(p, "holm") == pytest.approx([0.03, 0.06, 0.06, 0.02])
        assert adjust_p_values(p, "fdr") == pytest.approx([0.02, 0.04, 0.04, 0.02])


class TestRefusals:
    """What cannot be computed is reported, never replaced by a number."""

    @pytest.mark.parametrize("request_, message", [
        (TestRequest("vibes", ["extra", "drug"]), "unsupported"),
        (TestRequest("welch_t", ["extra", "nope"]), "not in the file"),
        (TestRequest("welch_t", ["extra"]), "two columns"),
        (TestRequest("welch_t", ["drug", "extra"]), "not entirely numeric"),
        (TestRequest("welch_t", ["extra", "drug"], ["one", "three"]), "not found"),
        (TestRequest("anova", ["extra", "drug"]), "needs 3"),
        (TestRequest("pearson", ["extra", "drug"]), "not entirely numeric"),
    ])
    def test_bad_request(self, sleep, request_, message):
        with pytest.raises(StatisticsError, match=message):
            run_test(sleep, request_)

    @pytest.mark.parametrize("test", ["welch_t", "mann_whitney"])
    def test_constant_outcome(self, test):
        df = pd.DataFrame({"v": [1.0] * 6, "g": list("aaabbb")})
        with pytest.raises(StatisticsError):
            run_test(df, TestRequest(test, ["v", "g"]))

    def test_partial_failure_keeps_the_rest(self, sleep):
        results, skipped = run_tests(
            sleep, [TestRequest("welch_t", ["extra", "drug"]), TestRequest("welch_t", ["x", "drug"])])
        assert len(results) == 1 and len(skipped) == 1
        assert results[0].correction == "none"  # a failed test is not a comparison

    def test_missing_values_are_dropped_and_said(self, sleep):
        sleep.loc[0, "extra"] = np.nan
        r = run_test(sleep, TestRequest("welch_t", ["extra", "drug"]))
        assert r.n == 19 and "1 row(s)" in r.warnings[0]

    def test_infinite_odds_ratio_stays_json_safe(self):
        r = run_test(table(0, 4, 4, 0), TestRequest("fisher", ["arm", "outcome"]))
        assert r.effect_size is None and r.p_value == pytest.approx(2 / 70)
        assert "inf" not in format_result(r)

    def test_significance_uses_the_corrected_p_value(self, plants):
        requests = [TestRequest("welch_t", ["weight", "group"], g)
                    for g in (["ctrl", "trt2"], ["ctrl", "trt1"], ["trt1", "trt2"])]
        results, _ = run_tests(plants, requests)
        assert results[0].p_value < 0.05 < results[0].p_adjusted
        assert results[0].significant is False


class TestLoading:
    @pytest.mark.parametrize("text, name", [
        ("dose,effet\n1.5,2.5\n2.5,3.5\n", "a.csv"),
        ("dose;effet\n1,5;2,5\n2,5;3,5\n", "b.csv"),
        ("dose;effet\n1.5;2.5\n2.5;3.5\n", "c.csv"),
        ("dose\teffet\n1.5\t2.5\n2.5\t3.5\n", "d.tsv"),
    ])
    def test_separators_and_decimals(self, tmp_path, text, name):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        df = load_dataset(str(path))
        assert list(df.columns) == ["dose", "effet"]
        assert df["dose"].tolist() == [1.5, 2.5]

    def test_excel_encodings(self, tmp_path):
        for i, encoding in enumerate(("utf-8-sig", "cp1252")):
            path = tmp_path / f"{i}.csv"
            path.write_text("durée;groupe\n1;témoin\n", encoding=encoding)
            assert list(load_dataset(str(path)).columns) == ["durée", "groupe"]

    @pytest.mark.parametrize("text", ["", "a,b\n"])
    def test_no_data(self, tmp_path, text):
        path = tmp_path / "e.csv"
        path.write_text(text)
        with pytest.raises(StatisticsError):
            load_dataset(str(path))


def reply(content):
    message = SimpleNamespace(content=content if isinstance(content, str) else json.dumps(content))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_agent():
    agent = AnalysisAgent(use_local_llm=False)
    agent.llm_client = object()
    return agent


PLAN = AnalysisPlan(primary_analysis="Test drug effects", corrections="holm")


class TestAgent:
    async def test_numbers_from_the_llm_are_ignored(self, sleep):
        llm = AsyncMock(return_value=reply({"tests": [{
            "test": "welch_t", "columns": ["extra", "drug"],
            "statistic": 99, "p_value": 0.0001, "significant": True, "interpretation": "Cure!",
        }]}))
        with patch("agents.analysis.get_llm_completion", llm):
            results, skipped = await make_agent().run_statistical_tests(sleep, PLAN)
        assert skipped == []
        assert results[0].p_value == pytest.approx(0.07939, abs=1e-5)
        assert results[0].significant is False
        assert "Cure" not in results[0].interpretation

    async def test_old_style_reply_yields_no_result(self, sleep):
        llm = AsyncMock(return_value=reply({"t-test": {"statistic": 2.5, "p_value": 0.04}}))
        with patch("agents.analysis.get_llm_completion", llm):
            results, skipped = await make_agent().run_statistical_tests(sleep, PLAN)
        assert results == [] and skipped

    async def test_measurements_are_not_sent(self, sleep):
        llm = AsyncMock(return_value=reply({"tests": []}))
        with patch("agents.analysis.get_llm_completion", llm):
            await make_agent().run_statistical_tests(sleep, PLAN)
        prompt = llm.call_args.kwargs["messages"][0]["content"]
        assert "extra: numeric" in prompt and "(one, two)" in prompt
        assert "-1.6" not in prompt
        assert all(name in prompt for name in TESTS)

    async def test_no_llm_and_no_result(self, sleep):
        agent = AnalysisAgent(use_local_llm=False)
        agent.llm_client = None
        results, skipped = await agent.run_statistical_tests(sleep, PLAN)
        assert results == [] and skipped
        assert "No statistical test" in await make_agent().interpret_results([], Hypothesis())


class TestWorkflow:
    @pytest.fixture
    def scientist(self):
        cs = CoScientist()
        cs.context_memory.research_goal = ResearchGoal(title="Sleep")
        hyp = Hypothesis(title="Drug two helps")
        cs.context_memory.hypotheses[hyp.id] = hyp
        cs.analysis_agent.llm_client = cs.writing_agent.llm_client = object()
        return cs, hyp

    async def test_results_reach_the_manuscript_unchanged(self, scientist, sleep, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cs, hyp = scientist
        sleep.to_csv("sleep.csv", index=False)
        llm = AsyncMock(return_value=reply({"tests": [{"test": "welch_t", "columns": ["extra", "drug"]}]}))
        with patch("agents.analysis.get_llm_completion", llm):
            await cs.run_analysis_cycle(hyp.id, "sleep.csv")
            out = await cs.run_analysis_cycle(hyp.id, "sleep.csv")
        assert out["skipped"] == [] and len(out["results"]) == 1
        assert len(cs.context_memory.statistical_results) == 1  # not listed twice

        writer = AsyncMock(return_value=reply("Prose."))
        with patch("agents.writing.get_llm_completion", writer):
            manuscript = await cs.run_writing_cycle()
        prompt = writer.call_args.kwargs["messages"][0]["content"]
        assert "p = 0.0794" in prompt
        [line] = manuscript.sections["results"].computed_results
        assert "Drug two helps; sleep.csv" in line and "p = 0.0794" in line

    async def test_manuscript_without_data_says_so(self, scientist, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cs, _ = scientist
        writer = AsyncMock(return_value=reply("Prose."))
        with patch("agents.writing.get_llm_completion", writer):
            manuscript = await cs.run_writing_cycle()
        assert "No statistical test was run." in writer.call_args.kwargs["messages"][0]["content"]
        assert manuscript.sections["results"].computed_results == ["No statistical test was run."]

    def test_plan_follows_the_protocol(self, scientist):
        cs, hyp = scientist
        assert cs._analysis_plan(hyp).corrections == "holm"
        cs.context_memory.experimental_protocols[hyp.id] = ExperimentalProtocol(
            statistical_tests=["t-test"], alpha_level=0.01, corrections="FDR")
        plan = cs._analysis_plan(hyp)
        assert (plan.statistical_tests, plan.alpha_level, plan.corrections) == (["t-test"], 0.01, "fdr")


def test_latex_export_escapes_computed_lines(tmp_path):
    section = ManuscriptSection("results", "Results", "Prose.", ["dose_mg: p < 0.0001; 95% CI"])
    path = WritingAgent(use_local_llm=False).export_to_latex(
        Manuscript("T", {"results": section}), str(tmp_path / "p.tex"))
    text = open(path, encoding="utf-8").read()
    assert r"dose\_mg: p \textless{} 0.0001; 95\% CI" in text
