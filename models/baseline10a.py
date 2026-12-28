"""
Baseline 10 A — B8 + player attention.

Players attend to each other within each frame before B8's team-split pooling
(B8: players never interact). Everything else is the trained B8.

    python -m utils.cache_features        # once, shared by B10 A, B and C
    python -m models.baseline10a
"""

from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig
from torch import nn

from models.baseline8 import PersonTemporalLSTM
from models.baseline10_common import B8AttentionClassifier, train_stage_b


class PlayerAttention(nn.Module):
    """B10 A: residual self-attention between the players of one frame.

    Works in a ``dim``-wide bottleneck. A learned embedding tells the block
    which team each player is on. The output projection starts at zero, so an
    untrained block is an identity and training starts from B8's behaviour.
    """

    def __init__(self, width: int, dim: int = 256, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.down = nn.Linear(width, dim)
        self.team_embedding = nn.Embedding(2, dim)
        self.encoder = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=2 * dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.up = nn.Linear(dim, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(
        self, x: torch.Tensor, masks: torch.Tensor, team_ids: torch.Tensor,
    ) -> torch.Tensor:
        """``x (B, T, P, W)``, ``masks (B, P)``, ``team_ids (B, P)`` → ``(B, T, P, W)``."""
        B, T, P, _ = x.shape
        # Padded slots carry team id -1; clamp for the lookup, they are masked below.
        tokens = self.down(x) + self.team_embedding(team_ids.clamp_min(0))[:, None]
        # A clip without players would mask every key and give NaN: leave its
        # slots visible to each other, the pooling still ignores them.
        padding = ~masks & masks.any(dim=1, keepdim=True)
        padding = padding[:, None].expand(B, T, P).reshape(B * T, P)
        out = self.encoder(tokens.reshape(B * T, P, -1), src_key_padding_mask=padding)
        return x + self.up(out).view_as(x)


class PlayerAttentionClassifier(B8AttentionClassifier):
    """B8 with attention between the players before team pooling."""

    def __init__(self, person_model: PersonTemporalLSTM, attention: dict | None = None, **kwargs) -> None:
        super().__init__(person_model, pool="concat", **kwargs)
        self.player_attention = PlayerAttention(2 * person_model.lstm_hidden, **(attention or {}))

    def _player_sequences(
        self, crops: torch.Tensor, masks: torch.Tensor, team_ids: torch.Tensor,
    ) -> torch.Tensor:
        repr_ = super()._player_sequences(crops, masks, team_ids)
        return self.player_attention(repr_, masks, team_ids)


@hydra.main(config_path="../configs", config_name="baseline10a", version_base=None)
def train_test(cfg: DictConfig) -> None:
    train_stage_b(cfg, "baseline10a", PlayerAttentionClassifier)


if __name__ == "__main__":
    train_test()
