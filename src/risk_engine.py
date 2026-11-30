"""Transparent credit-risk and expected-credit-loss calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskAssessment:
    probability_of_default: float
    risk_category: str


def classify_risk(probability_of_default: float) -> str:
    """Classify PD using documented decision-support thresholds."""
    if not 0 <= probability_of_default <= 1:
        raise ValueError("Probability of default must be between 0 and 1.")
    if probability_of_default < 0.20:
        return "Low"
    if probability_of_default < 0.50:
        return "Medium"
    return "High"


def calculate_ecl(
    probability_of_default: float,
    loss_given_default: float,
    exposure_at_default: float,
    scenario_weight: float = 1.0,
) -> float:
    """Calculate weighted ECL = PD * LGD * EAD * scenario_weight."""
    if not 0 <= probability_of_default <= 1:
        raise ValueError("Probability of default must be between 0 and 1.")
    if not 0 <= loss_given_default <= 1:
        raise ValueError("Loss given default must be between 0 and 1.")
    if exposure_at_default < 0:
        raise ValueError("Exposure at default cannot be negative.")
    if not 0 <= scenario_weight <= 1:
        raise ValueError("Scenario weight must be between 0 and 1.")
    return probability_of_default * loss_given_default * exposure_at_default * scenario_weight
