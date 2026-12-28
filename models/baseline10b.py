"""
Baseline 10 B — B8 with temporal attention.

Self-attention over the 9 frames replaces scene LSTM 2, its skip projection
and the Conv1d fusion. Everything else is the trained B8.

    python -m utils.cache_features        # once, shared by B10 A, B and C
    python -m models.baseline10b
"""

from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig
from torch import nn

from models.baseline8 import PersonTemporalLSTM
from models.baseline10_common import B8AttentionClassifier, train_stage_b


class TemporalAttention(nn.Module):
    """B10 B: Transformer layer over the frames, summarised by a CLS token."""

    def __init__(
        self, width: int, dim: int = 512, out_dim: int = 128, T: int = 9,
        heads: int = 8, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.project = nn.Linear(width, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.positions = nn.Parameter(torch.zeros(1, T + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.positions, std=0.02)
        self.encoder = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=2 * dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, scene: torch.Tensor) -> torch.Tensor:
        """``(B, T, W)`` scene sequence → ``(B, out_dim)`` clip summary."""
        tokens = torch.cat([self.cls.expand(len(scene), -1, -1), self.project(scene)], dim=1)
        encoded = self.encoder(tokens + self.positions)
        return self.out(self.norm(encoded[:, 0]))


class TemporalAttentionClassifier(B8AttentionClassifier):
    """B8 with self-attention over the frames as the scene model."""

    def __init__(self, person_model: PersonTemporalLSTM, attention: dict | None = None, **kwargs) -> None:
        super().__init__(person_model, pool="concat", **kwargs)
        self.temporal_attention = TemporalAttention(
            self.lstm2.input_size, dim=self.lstm2_hidden, out_dim=self.lstm2_hidden // 4,
            T=self.T, **(attention or {}),
        )
        del self.lstm2, self.scene_project, self.conv_projection

    def _summarize_scene(self, scene: torch.Tensor) -> torch.Tensor:
        return self.temporal_attention(scene)


@hydra.main(config_path="../configs", config_name="baseline10b", version_base=None)
def train_test(cfg: DictConfig) -> None:
    train_stage_b(cfg, "baseline10b", TemporalAttentionClassifier)


if __name__ == "__main__":
    train_test()
