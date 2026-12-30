from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veagentbench.metrics.longmemeval._longmemeval import LongMemEvalMetric
from veagentbench.metrics.longmemeval.schema import LongMemEvalEvaluationOutput


@pytest.mark.parametrize("task", ["single-session-user", "single-session-user-abs"])
def test_sync_evaluator_uses_structured_prompt_for_supplied_model(task):
    model = Mock()
    result = LongMemEvalEvaluationOutput(is_correct=True, explanation="ok")
    model.generate.return_value = result
    metric = SimpleNamespace(model=model, using_native_model=False)
    assert LongMemEvalMetric._evaluate_response(metric, task, "who?", "unknown", "unknown") == result
    prompt = model.generate.call_args.args[0]
    assert "is_correct" in prompt
    assert ("unanswerable question" in prompt) == task.endswith("-abs")
    assert model.generate.call_args.kwargs["schema"] is LongMemEvalEvaluationOutput


@pytest.mark.parametrize("answer, expected", [("Yes.", True), ("NO", False)])
def test_answer_check_verdict(answer, expected):
    assert LongMemEvalMetric._parse_llm_evaluation(None, answer)[0] is expected
