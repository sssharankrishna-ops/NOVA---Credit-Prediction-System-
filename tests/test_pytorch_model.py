import torch

from src.pytorch_model import CreditRiskNet


def test_pytorch_network_outputs_one_logit_per_row() -> None:
    model = CreditRiskNet(input_size=12)
    output = model(torch.randn(8, 12))
    assert output.shape == (8,)
