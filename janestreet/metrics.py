import numpy as np
import torch
import torch.nn as nn

def r2_weighted(y_true, y_pred, sample_weight):
    r2 = 1 - np.average((y_pred - y_true) ** 2, weights=sample_weight) / (
        np.average((y_true) ** 2, weights=sample_weight) + 1e-38
    )
    return r2


class WeightedR2Loss(nn.Module):
    """
    PyTorch loss function for weighted R^2 (Zero-Mean).
    Minimizing this loss is equivalent to Maximizing the Weighted R^2 score.
    
    Loss = sum(w * (y_pred - y_true)^2) / (sum(w * y_true^2) + epsilon)
    """
    def __init__(self, epsilon: float = 1e-38) -> None:
        super(WeightedR2Loss, self).__init__()
        self.epsilon = epsilon

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        weights: torch.Tensor
    ) -> torch.Tensor:
        y_pred = y_pred.reshape(-1)
        y_true = y_true.reshape(-1)
        weights = weights.reshape(-1)
        
        numerator = torch.sum(weights * (y_pred - y_true) ** 2)
        denominator = torch.sum(weights * y_true ** 2) + self.epsilon
        
        loss = numerator / denominator
        return loss
    
class WeightedMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true, weights):
        y_pred = y_pred.reshape(-1)
        y_true = y_true.reshape(-1)
        weights = weights.reshape(-1)
        return torch.mean(weights * (y_pred - y_true)**2)