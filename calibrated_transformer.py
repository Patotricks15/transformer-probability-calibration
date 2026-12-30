"""PyTorch decoder wrapper with positive global or input-dependent temperature."""
from __future__ import annotations

import torch
from torch import nn


class GlobalTemperature(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_temperature.clamp(-3.0, 4.0)).expand(logits.shape[0])


class AdaptiveTemperature(nn.Module):
    """Scale each example without changing its class ordering."""

    def __init__(self, base_log_temperature: float, hidden_size: int = 8) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(4, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, base_log_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != 4:
            raise ValueError("Expected logits of shape (batch, 4)")
        centered = logits - logits.mean(dim=1, keepdim=True)
        sorted_logits = centered.sort(dim=1).values
        log_temperature = self.network(sorted_logits).squeeze(1).clamp(-3.0, 4.0)
        return log_temperature.exp()


class CalibratedTransformer(nn.Module):
    """Frozen causal LM plus a scalar temperature head for four answer tokens."""

    def __init__(self, transformer: nn.Module, answer_token_ids: list[int],
                 head: GlobalTemperature | AdaptiveTemperature) -> None:
        super().__init__()
        if len(answer_token_ids) != 4 or len(set(answer_token_ids)) != 4 or min(answer_token_ids) < 0:
            raise ValueError("Expected four distinct nonnegative answer token IDs")
        self.transformer = transformer
        self.transformer.requires_grad_(False)
        self.transformer.eval()
        self.register_buffer("answer_token_ids", torch.tensor(answer_token_ids, dtype=torch.long))
        self.head = head

    def train(self, mode: bool = True) -> CalibratedTransformer:
        super().train(mode)
        self.transformer.eval()
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or input_ids.shape[1] == 0:
            raise ValueError("input_ids and attention_mask must have matching (batch, sequence) shapes")
        if not bool(attention_mask[:, -1].all()):
            raise ValueError("Last token must be unpadded; use left padding")
        with torch.no_grad():
            output = self.transformer(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1)
            logits = output.logits[:, -1, :].index_select(1, self.answer_token_ids)
        calibration_logits = logits.to(dtype=next(self.head.parameters()).dtype)
        temperature = self.head(calibration_logits)
        return {"logits": logits, "temperature": temperature,
                "probabilities": (calibration_logits / temperature[:, None]).softmax(dim=-1)}
