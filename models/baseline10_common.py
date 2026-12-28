"""
Stage B training shared by B10 A, B and C.

The variants differ only in their model class, so the setup lives here once;
the epochs, logging and checkpoints are ``utils.trainer.Trainer``'s, as for
every other baseline. Each variant starts from the complete trained B8: first
the new attention warms up with B8 frozen, then B8 joins at a very small LR.
Inputs are cached backbone features — see ``utils/cache_features.py``.
"""

from __future__ import annotations

import os
os.environ["MPLBACKEND"] = "Agg"  # before any import that may pull in pyplot (see baseline8)

import torch
from omegaconf import DictConfig
from torch import nn, optim
from torch.utils.data import DataLoader

from configs.labels import GROUP_ACTIVITY_TO_IDX, NUM_GROUP_ACTIVITIES, NUM_PERSON_ACTIONS
from models.baseline8 import (
    GroupTemporalClassifier,
    PersonTemporalLSTM,
    _checkpoint_state,
    _person_dims,
    temporal_crop_unpack,
)
from utils.load_model_config import build_scheduler
from utils.trainer import Trainer
from utils.utility import get_device, inverse_freq_weights, load_model


class B8AttentionClassifier(GroupTemporalClassifier):
    """Base of the B10 variants: a trained B8 with one part made attention."""

    def train(self, mode: bool = True):
        # Dropout and the LSTMs follow the mode even while B8 is frozen: cuDNN
        # cannot backpropagate through an LSTM in eval mode. BatchNorm keeps
        # B8's statistics, which micro-batches of 4 would otherwise overwrite.
        nn.Module.train(self, mode)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self


def load_b8(
    model: B8AttentionClassifier, b8_state: dict,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Copy B8's weights into ``model``; return ``(attention, B8)`` parameters.

    The B8 list leaves out what never trains: the ResNet and the action head.
    """
    missing, unexpected = model.load_state_dict(b8_state, strict=False)
    new = {k.split(".")[0] for k in missing}
    # Only B removes modules: the scene model that its attention replaces.
    dropped = {k.split(".")[0] for k in unexpected}
    if len(new) != 1 or not next(iter(new)).endswith(("_attention", "_pooling")):
        raise ValueError(f"B8 checkpoint does not fill {sorted(new)}.")
    if not dropped <= {"lstm2", "scene_project", "conv_projection"}:
        raise ValueError(f"B8 checkpoint has unknown modules {sorted(dropped)}.")

    attention, b8 = [], []
    for name, p in model.named_parameters():
        if name.split(".")[0] in new:
            attention.append(p)
        elif not name.startswith(("person.extractor.", "person.action_head.")):
            b8.append(p)
    return attention, b8


def set_trainable(params: list[nn.Parameter], trainable: bool) -> None:
    for p in params:
        p.requires_grad = trainable


def build_person(checkpoint: str, cfg: DictConfig, prefix: str = "") -> PersonTemporalLSTM:
    """Unloaded player model with the LSTM 1 sizes stored in ``checkpoint``."""
    hidden, layers = _person_dims(_checkpoint_state(checkpoint), prefix=prefix)
    return PersonTemporalLSTM(
        num_actions=NUM_PERSON_ACTIONS, backbone_name=cfg.model.name, checkpoint=None,
        lstm_hidden=hidden, lstm_layers=layers, dropout=cfg.dropout, pretrained_backbone=False,
    )


def build_model(
    model_cls: type[GroupTemporalClassifier], person: PersonTemporalLSTM, cfg: DictConfig,
) -> GroupTemporalClassifier:
    return model_cls(
        person, attention=dict(cfg.attention), lstm2_hidden=cfg.lstm2.hidden_dim,
        T=cfg.n_frames, hidden_dim=cfg.stage_b.hidden_dim, dropout=cfg.stage_b.dropout,
    )


def train_stage_b(cfg: DictConfig, name: str, model_cls: type[GroupTemporalClassifier]) -> None:
    from utils.cache_features import CachedFeatureDataset, collate_features

    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)
    sb = cfg.stage_b
    if cfg.batch_size % cfg.micro_batch_size:
        raise ValueError("batch_size must be divisible by micro_batch_size.")

    train_set, val_set, test_set = (
        CachedFeatureDataset(cfg.cache_dir, split) for split in ("train", "validation", "test")
    )
    # Features are memory-mapped from the SSD, so loading in-process is enough.
    kwargs = dict(batch_size=cfg.micro_batch_size, collate_fn=collate_features)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **kwargs)
    val_loader = DataLoader(val_set, **kwargs)
    test_loader = DataLoader(test_set, **kwargs)

    person = build_person(cfg.b8_checkpoint, cfg, prefix="person.")
    model = build_model(model_cls, person, cfg).to(device)
    attention_params, b8_params = load_b8(model, _checkpoint_state(cfg.b8_checkpoint))

    weight = None
    if sb.class_weighted_loss:
        counts = torch.bincount(train_set.labels, minlength=NUM_GROUP_ACTIVITIES)
        weight = inverse_freq_weights(counts, NUM_GROUP_ACTIVITIES).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)

    run_id = Trainer.next_run_id(name)
    trainer = Trainer(name, run_id, device=device)
    ckpt = f"{name}_stage_b_{run_id}.pt"
    stage_kwargs = dict(
        model=model, train_loader=train_loader, val_loader=val_loader, criterion=criterion,
        num_classes=NUM_GROUP_ACTIVITIES, checkpoint_name=ckpt,
        class_to_idx=GROUP_ACTIVITY_TO_IDX, batch_unpack=temporal_crop_unpack,
        accum_steps=cfg.batch_size // cfg.micro_batch_size,
        patience=sb.early_stopping_patience, tb_prefix="StageB", select_metric="acc",
    )

    # Phase 1 — warm-up: B8 frozen, only the attention trains.
    set_trainable(b8_params, False)
    print(f"  {name}: {sum(p.numel() for p in attention_params):,} attention parameters, "
          f"{sum(p.numel() for p in b8_params):,} B8 parameters")
    trainer.run_stage(
        optimizer=optim.AdamW(attention_params, lr=sb.warmup_lr, weight_decay=sb.weight_decay),
        num_epochs=sb.warmup_epochs, stage="B-warmup", desc=f"{name}-warmup", **stage_kwargs,
    )

    # Phase 2 — fine-tune from the best warm-up epoch: B8 joins at a very small
    # LR. Its group comes first, so the logged learning rate is B8's.
    load_model(ckpt, model)
    set_trainable(b8_params, True)
    optimizer = optim.AdamW(
        [{"params": b8_params, "lr": sb.learning_rate},
         {"params": attention_params, "lr": sb.attention_lr}],
        weight_decay=sb.weight_decay,
    )
    best_acc = trainer.run_stage(
        optimizer=optimizer, scheduler=build_scheduler(optimizer, cfg),
        num_epochs=sb.num_epochs, stage="B-ft", desc=f"{name}-ft", **stage_kwargs,
    )

    load_model(ckpt, model)  # best epoch
    trainer.run_test(
        model=model, test_loader=test_loader, criterion=criterion,
        num_classes=NUM_GROUP_ACTIVITIES, batch_unpack=temporal_crop_unpack,
        best_val_f1=best_acc,
        hparam_dict={
            "baseline": name,
            "batch_size": cfg.batch_size,
            "micro_batch_size": cfg.micro_batch_size,
            "n_frames": cfg.n_frames,
            "train_views": train_set.num_views,
            "b8_checkpoint": cfg.b8_checkpoint,
            "warmup_epochs": sb.warmup_epochs,
            "warmup_lr": sb.warmup_lr,
            "stage_b_epochs": sb.num_epochs,
            "stage_b_lr": sb.learning_rate,
            "attention_lr": sb.attention_lr,
            "stage_b_patience": sb.early_stopping_patience,
            "lstm2_hidden": cfg.lstm2.hidden_dim,
            "dropout": float(cfg.dropout),
            "seed": cfg.seed,
        },
    )
    trainer.close()
