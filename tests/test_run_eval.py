from eval.run_eval import is_infra_error, summarise


def result(stop="submitted", correct=True, error_text=None, **kw):
    trace = [{"role": "error", "text": error_text}] if error_text else []
    return {"id": "1", "difficulty": "simple", "correct": correct, "last_ok_correct": correct,
            "stop": stop, "turns": 2, "input_tokens": 10, "output_tokens": 5, "seconds": 1.0,
            "trace": trace, "gold_error": None, **kw}


def test_connection_errors_are_infra_errors():
    assert is_infra_error(result("error", False, "APIConnectionError: Connection error."))
    assert not is_infra_error(result("error", False, "ValueError: bad tool args"))
    assert not is_infra_error(result())


def test_summary_excludes_infra_and_gold_errors():
    rs = [result(), result(correct=False, stop="no_tool_calls"),
          result("error", False, "APIConnectionError: Connection error."),
          result(correct=False, gold_error="timeout")]
    s = summarise(rs)
    assert s["n"] == 2
    assert s["execution_accuracy"] == 0.5
    assert s["excluded_infra_errors"] == 1
    assert s["excluded_gold_errors"] == 1
