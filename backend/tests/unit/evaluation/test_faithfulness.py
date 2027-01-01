"""Completeness and score validity of a single faithfulness result."""

import pytest

from coffee_curator.evaluation.faithfulness import validate_faithfulness_output
from coffee_curator.evaluation.models import FaithfulnessEvalOutput, StatementVerdict


@pytest.mark.parametrize(
    (
        "case",
        "eval_output",
        "expected_status",
        "expected_score",
        "expected_reason",
        "expected_missing",
        "expected_unexpected",
    ),
    [
        (
            "exact_1_to_1_match",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 있음"),
                    StatementVerdict("주장 B", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.5,
            None,
            (),
            (),
        ),
        (
            "reordered_verdicts_and_whitespace_only_difference",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A", "주장   B "),
                verdicts=(
                    StatementVerdict("주장 B", 0, "근거 없음"),
                    StatementVerdict(" 주장  A", 1, "근거 있음"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.5,
            None,
            (),
            (),
        ),
        (
            "duplicate_extracted_statements_with_matching_multiplicity",
            FaithfulnessEvalOutput(
                score=2 / 3,
                statements=("주장 A", "주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 B", 0, "근거 없음"),
                    StatementVerdict("주장 A", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "scored",
            2 / 3,
            None,
            (),
            (),
        ),
        (
            "omitted_verdict_like_q002_and_q014",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(StatementVerdict("주장 A", 1, "근거 있음"),),
                llm_calls=2,
            ),
            "failed",
            None,
            "missing_verdicts",
            ("주장 B",),
            (),
        ),
        (
            "extra_verdict_for_nonexistent_statement",
            FaithfulnessEvalOutput(
                score=0.5,
                statements=("주장 A",),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 있음"),
                    StatementVerdict("없는 주장", 0, "근거 없음"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "unexpected_verdicts",
            (),
            ("없는 주장",),
        ),
        (
            "duplicate_verdict_and_missing_other_statement",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 A", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "statement_verdict_mismatch",
            ("주장 B",),
            ("주장 A",),
        ),
        (
            "mutated_verdict_statement_text",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("주장 B 변형", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "statement_verdict_mismatch",
            ("주장 B",),
            ("주장 B 변형",),
        ),
        (
            "empty_extracted_statement",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A", "   "),
                verdicts=(
                    StatementVerdict("주장 A", 1, "근거 1"),
                    StatementVerdict("   ", 1, "근거 2"),
                ),
                llm_calls=2,
            ),
            "failed",
            None,
            "empty_statement",
            (),
            (),
        ),
        (
            "empty_verdict_reason",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A",),
                verdicts=(StatementVerdict("주장 A", 1, "   "),),
                llm_calls=2,
            ),
            "failed",
            None,
            "empty_verdict_reason",
            (),
            (),
        ),
        (
            "invalid_verdict_value",
            FaithfulnessEvalOutput(
                score=1.0,
                statements=("주장 A",),
                verdicts=(StatementVerdict("주장 A", 2, "근거 있음"),),
                llm_calls=2,
            ),
            "failed",
            None,
            "invalid_verdict_value",
            (),
            (),
        ),
        (
            "zero_extracted_statements_is_unscoreable",
            FaithfulnessEvalOutput(
                score=None,
                statements=(),
                verdicts=(),
                llm_calls=1,
                unscoreable_reason="no_statements_extracted",
            ),
            "unscoreable",
            None,
            "no_statements_extracted",
            (),
            (),
        ),
        (
            "all_verdicts_zero_is_valid_zero_score",
            FaithfulnessEvalOutput(
                score=0.0,
                statements=("주장 A", "주장 B"),
                verdicts=(
                    StatementVerdict("주장 A", 0, "근거 없음 1"),
                    StatementVerdict("주장 B", 0, "근거 없음 2"),
                ),
                llm_calls=2,
            ),
            "scored",
            0.0,
            None,
            (),
            (),
        ),
    ],
)
def test_validate_faithfulness_output_enforces_completeness_truth_table(
    case: str,
    eval_output: FaithfulnessEvalOutput,
    expected_status: str,
    expected_score: float | None,
    expected_reason: str | None,
    expected_missing: tuple[str, ...],
    expected_unexpected: tuple[str, ...],
) -> None:
    del case
    validated = validate_faithfulness_output(eval_output)

    assert validated.status == expected_status
    if expected_score is None:
        assert validated.score is None
    else:
        assert validated.score == pytest.approx(expected_score)
    assert validated.error_reason == expected_reason
    assert validated.missing_statements == expected_missing
    assert validated.unexpected_statements == expected_unexpected
