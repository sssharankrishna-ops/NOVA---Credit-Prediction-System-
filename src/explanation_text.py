"""Generate grounded credit-risk summaries without changing model outputs."""

from __future__ import annotations

from src.risk_engine import classify_risk


def generate_credit_summary(
    probability: float,
    risk_category: str | None = None,
    top_factors: list[dict[str, object]] | None = None,
    loan_amount: float | None = None,
) -> str:
    category = risk_category or classify_risk(probability)
    summary = (
        f"The model estimates a {probability:.1%} probability of terminal default "
        f"and classifies the application as {category} risk."
    )
    if top_factors:
        parts = []
        for factor in top_factors[:5]:
            name = str(factor["feature"]).replace("_", " ")
            direction = "increases" if float(factor["shap_value"]) > 0 else "reduces"
            parts.append(f"{name} {direction} the estimated risk")
        summary += " Main modeled factors: " + "; ".join(parts) + "."
    if loan_amount is not None:
        summary += f" The recorded requested loan amount is ${loan_amount:,.0f}."
    summary += " This is decision support, not an approval or rejection decision."
    return summary
