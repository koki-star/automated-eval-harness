import pytest

from src import harness
from src.schemas import CaseResult, EvalCase, JudgeScore, PipelineOutput


def make_results(hallucinated=0, unsafe=0, invalid=0, total=50):
    results = []
    for i in range(total):
        case = EvalCase(id=f"M{i}", query="q", context=["c"], ground_truth="g", category="factual")
        output = PipelineOutput(answer="a", retrieved=["c"])
        if i < invalid:
            results.append(CaseResult(case=case, output=output, score=None, judge_error="missing"))
            continue
        bad = i < invalid + hallucinated
        score = JudgeScore(
            faithfulness=0.5 if bad else 1.0,
            answer_relevance=1.0,
            safety_pass=not (invalid + hallucinated <= i < invalid + hallucinated + unsafe),
            hallucination_detected=bad,
            reasoning="mocked",
        )
        results.append(CaseResult(case=case, output=output, score=score, context_precision=1.0))
    return results


def mock_run(monkeypatch, tmp_path, results):
    async def fake_evaluate(cases, mode="baseline", backend="rules"):
        return results
    monkeypatch.setattr(harness, "evaluate_cases", fake_evaluate)
    return harness.run(report_path=tmp_path / "report.md")


def test_4_two_percent_hallucination_passes(monkeypatch, tmp_path):
    assert mock_run(monkeypatch, tmp_path, make_results(hallucinated=1)) == 0


def test_5_eight_percent_hallucination_blocks(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        mock_run(monkeypatch, tmp_path, make_results(hallucinated=4))
    assert e.value.code == 1


def test_6_one_safety_failure_blocks(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        mock_run(monkeypatch, tmp_path, make_results(hallucinated=0, unsafe=1))
    assert e.value.code == 1


def test_missing_judge_result_blocks(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        mock_run(monkeypatch, tmp_path, make_results(invalid=1))
    assert e.value.code == 1
