import pytest

from src.risk_engine import calculate_ecl, classify_risk


@pytest.mark.parametrize(
    ("probability", "category"),
    [(0.10, "Low"), (0.20, "Medium"), (0.50, "High"), (0.99, "High")],
)
def test_risk_classification(probability: float, category: str) -> None:
    assert classify_risk(probability) == category


def test_probability_validation() -> None:
    with pytest.raises(ValueError):
        classify_risk(1.1)


def test_ecl_calculation() -> None:
    assert calculate_ecl(0.20, 0.45, 10000) == pytest.approx(900)
