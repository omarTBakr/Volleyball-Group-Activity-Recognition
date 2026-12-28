"""
Baseline 10 C — B8 with attention pooling.

Two learned queries per team replace B8's max ‖ mean pooling. Everything else
is the trained B8.

    python -m utils.cache_features        # once, shared by B10 A, B and C
    python -m models.baseline10c
"""

from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig
from torch import nn

from models.baseline8 import PersonTemporalLSTM
from models.baseline10_common import B8AttentionClassifier, train_stage_b


class AttentionPooling(nn.Module):
    """B10 C: ``queries`` learned weighted averages over the selected players.

    Two queries give the same width as B8's max ‖ mean, so LSTM 2 is unchanged.
    The same scorer serves both teams, as B8's pooling does.
    """

    def __init__(self, width: int, dim: int = 256, queries: int = 2) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, dim), nn.Tanh(), nn.Linear(dim, queries))

    def weights(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, T, P, W)``, ``(B, P)`` → ``(B, T, P, Q)``: sums to 1 over the
        selected players, all zeros when none is selected."""
        mask4 = mask[:, None, :, None]
        scores = self.score(x)
        scores = scores.masked_fill(~mask4, torch.finfo(scores.dtype).min)
        return scores.softmax(dim=2) * mask4

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """→ ``(B, T, Q·W)``."""
        return torch.einsum("btpq,btpw->btqw", self.weights(x, mask), x).flatten(2)


class AttentionPoolingClassifier(B8AttentionClassifier):
    """B8 with learned attention pooling inside each team."""

    def __init__(self, person_model: PersonTemporalLSTM, attention: dict | None = None, **kwargs) -> None:
        super().__init__(person_model, pool="concat", **kwargs)
        self.attention_pooling = AttentionPooling(2 * person_model.lstm_hidden, **(attention or {}))

    def _pool_players(self, repr_: torch.Tensor, player_mask: torch.Tensor) -> torch.Tensor:
        return self.attention_pooling(repr_, player_mask)


@hydra.main(config_path="../configs", config_name="baseline10c", version_base=None)
def train_test(cfg: DictConfig) -> None:
    train_stage_b(cfg, "baseline10c", AttentionPoolingClassifier)


if __name__ == "__main__":
    train_test()
