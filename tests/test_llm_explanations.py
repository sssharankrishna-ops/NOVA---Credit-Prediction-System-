import pytest
from unittest.mock import patch

from src.llm_explanations import create_grounded_explanation, select_factor_indices


def test_factor_selection_accepts_only_valid_indices() -> None:
    assert select_factor_indices('{"factor_indices":[2,0,9,0]}', 3) == [2, 0]


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        "[]",
        '{"factor_indices":"0"}',
        '{"factor_indices":[-1,4]}',
    ],
)
def test_factor_selection_rejects_invalid_responses(response: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        select_factor_indices(response, 3)


def test_structured_summary_keeps_prediction_and_allowlisted_factors() -> None:
    result = create_grounded_explanation(
        probability=0.37,
        risk_category="Medium",
        loan_amount=12000,
        top_factors=[
            {"feature": "interest rate", "shap_value": 0.3},
            {"feature": "fico score", "shap_value": -0.2},
        ],
    )
    assert result["mode"] == "structured"
    assert "37.0%" in result["text"]
    assert "Medium" in result["text"]
    assert "interest rate increases" in result["text"]
    assert "fico score reduces" in result["text"]


def test_huggingface_missing_model_falls_back_to_structured_summary() -> None:
    result = create_grounded_explanation(
        probability=0.37,
        risk_category="Medium",
        loan_amount=12000,
        top_factors=[{"feature": "interest rate", "shap_value": 0.3}],
        mode="huggingface",
        model_path="/does/not/exist",
    )
    assert result["mode"] == "structured_fallback"
    assert "37.0%" in result["text"]
    assert "interest rate increases" in result["text"]


def test_huggingface_selection_is_restricted_to_verified_factors(tmp_path) -> None:
    model_directory = tmp_path / "local-model"
    model_directory.mkdir()
    with patch(
        "src.llm_explanations._select_with_local_model",
        return_value=(
            [{"feature": "fico score", "shap_value": -0.2}],
            True,
        ),
    ):
        result = create_grounded_explanation(
            probability=0.37,
            risk_category="Medium",
            loan_amount=12000,
            top_factors=[
                {"feature": "interest rate", "shap_value": 0.3},
                {"feature": "fico score", "shap_value": -0.2},
            ],
            mode="huggingface",
            model_path=str(model_directory),
        )
    assert result["mode"] == "langchain_huggingface"
    assert "fico score reduces" in result["text"]
    assert "interest rate increases" not in result["text"]
