"""Grounded optional LangChain/Hugging Face explanation selection."""

from __future__ import annotations

import json
import logging
import os
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.explanation_text import generate_credit_summary


LOGGER = logging.getLogger(__name__)
PROMPT_TEMPLATE = """You select which verified model factors are most useful to mention.
Return only JSON in this exact shape: {{"factor_indices":[0,1]}}.
Choose no more than 3 indices from the supplied list. Never create factor names,
borrower details, probabilities, risk labels, or financial values.
Verified model factors:
{factors}
"""


def select_factor_indices(response: str, factor_count: int) -> list[int]:
    """Accept only a JSON list of valid zero-based indices."""
    parsed: Any = json.loads(response)
    if not isinstance(parsed, dict):
        raise ValueError("Explanation selector response must be a JSON object.")
    indices = parsed.get("factor_indices")
    if not isinstance(indices, list):
        raise ValueError("Explanation selector must return factor_indices.")
    valid: list[int] = []
    for index in indices:
        if type(index) is int and 0 <= index < factor_count and index not in valid:
            valid.append(index)
        if len(valid) == 3:
            break
    if not valid:
        raise ValueError("Explanation selector returned no approved factors.")
    return valid


@lru_cache(maxsize=2)
def _load_local_chain(model_path: str):
    from langchain_community.llms import HuggingFacePipeline
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        local_files_only=True,
    )
    generation_pipeline = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=80,
        do_sample=False,
    )
    llm = HuggingFacePipeline(pipeline=generation_pipeline)
    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def _select_with_local_model(
    factors: list[dict[str, object]],
    model_path: str,
) -> tuple[list[dict[str, object]], bool]:
    if not factors:
        return [], False

    allowed_factors = [
        {
            "index": index,
            "feature": str(factor["feature"]),
            "effect": "increases" if float(factor["shap_value"]) > 0 else "reduces",
        }
        for index, factor in enumerate(factors)
    ]
    try:
        chain = _load_local_chain(model_path)
        response = chain.invoke({"factors": json.dumps(allowed_factors)})
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        LOGGER.warning(
            "Could not run the local explanation model; using structured fallback: %s",
            exc,
        )
        return factors[:3], False

    try:
        selected_indices = select_factor_indices(response, len(factors))
    except (ValueError, TypeError, json.JSONDecodeError):
        LOGGER.warning("Local explanation model returned an invalid factor selection.")
        return factors[:3], False

    if not selected_indices:
        LOGGER.warning("Local explanation model selected no approved factors.")
        return factors[:3], False
    return [factors[index] for index in selected_indices], True


def create_grounded_explanation(
    *,
    probability: float,
    risk_category: str,
    loan_amount: float,
    top_factors: list[dict[str, object]],
    mode: str = "template",
    model_path: str | None = None,
) -> dict[str, str]:
    """Compose the explanation using model facts and an allowlisted factor set."""
    if mode not in {"template", "huggingface"}:
        raise ValueError("Explanation mode must be 'template' or 'huggingface'.")
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Probability must be a finite value between 0 and 1.")
    if not math.isfinite(loan_amount) or loan_amount < 0:
        raise ValueError("Loan amount must be a finite non-negative value.")

    grounded_factors: list[dict[str, object]] = []
    for factor in top_factors:
        feature = str(factor.get("feature", "")).strip()
        shap_value = factor.get("shap_value")
        if not feature:
            continue
        try:
            shap_number = float(shap_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(shap_number):
            grounded_factors.append(
                {"feature": feature, "shap_value": shap_number}
            )

    top_factors = grounded_factors
    selected_factors = top_factors[:3]
    explanation_mode = "structured"

    if mode == "huggingface":
        configured_path = model_path or os.getenv("NOVA_EXPLANATION_MODEL")
        if not configured_path:
            LOGGER.warning(
                "NOVA_EXPLANATION_MODEL is not configured; using structured fallback."
            )
        elif not Path(configured_path).is_dir():
            LOGGER.warning(
                "Local explanation model directory does not exist: %s",
                configured_path,
            )
        else:
            selected_factors, valid_selection = _select_with_local_model(
                top_factors,
                configured_path,
            )
            explanation_mode = (
                "langchain_huggingface"
                if valid_selection
                else "structured_fallback"
            )

        if explanation_mode == "structured":
            explanation_mode = "structured_fallback"

    return {
        "text": generate_credit_summary(
            probability,
            risk_category,
            selected_factors,
            loan_amount,
        ),
        "mode": explanation_mode,
    }
