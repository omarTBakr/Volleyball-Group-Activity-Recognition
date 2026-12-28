"""
Post-training evaluation script for baseline models.

Loads a saved model checkpoint, runs inference on the test split,
and generates all standard visualisation plots (confusion matrix,
classification report, precision-recall AUC, mAP vs F1).

Usage
-----
    uv run python -m utils.evaluate --model baseline1_run1.pt
    uv run python -m utils.evaluate --model baseline1_run1.pt --baseline baseline3
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.labels import (
    IDX_TO_GROUP_ACTIVITY,
    NUM_GROUP_ACTIVITIES,
    NUM_PERSON_ACTIONS,
)
from configs.path_config import BASE_DIR
from src.data.kaggle_data_loader import VolleyballDataset, collate_fn
from utils.load_model_config import build_transforms
from utils.plotting import (
    plot_classification_report,
    plot_confusion_matrix,
    plot_map_f1,
    plot_precision_recall_auc,
)
from utils.utility import get_device, load_model

# Per-baseline batch_unpack callables follow the same contract as
# utils.utility.BatchUnpack: ``batch → (model_inputs_tuple, target_tensor)`` or
# ``None`` to skip a batch. Defining the type alias here so any future baseline
# can register without circular imports.
from collections.abc import Callable

BatchUnpack = Callable[[Any], tuple[tuple[torch.Tensor, ...], torch.Tensor] | None]

# ── Constants ────────────────────────────────────────────────────────────────

CLASS_NAMES: list[str] = [
    IDX_TO_GROUP_ACTIVITY[i] for i in range(NUM_GROUP_ACTIVITIES)
]


# B10 A, B and C: name of the model class in ``models/<baseline>.py``.
B10_MODELS: dict[str, str] = {
    "baseline10a": "PlayerAttentionClassifier",
    "baseline10b": "TemporalAttentionClassifier",
    "baseline10c": "AttentionPoolingClassifier",
}


# ═════════════════════════════════════════════════════════════════════════════
# 1. Model & Dataset Factory
# ═════════════════════════════════════════════════════════════════════════════


def _first_classifier_linear(state: dict[str, Any]) -> torch.Size:
    """Shape ``(hidden_dim, classifier_in)`` of the classifier's first Linear.

    Not hardcoded to ``classifier.0.weight``: the index of the first Linear
    depends on whether the checkpoint predates the leading ``nn.Dropout`` (see
    ``remap_sequential_indices``). The first *2-D* ``classifier.N.weight`` is the
    first Linear — LayerNorm weights are 1-D.
    """
    linears = [
        k
        for k in state
        if re.fullmatch(r"classifier\.\d+\.weight", k) and state[k].dim() == 2
    ]
    if not linears:
        raise KeyError("no 2-D classifier.*.weight in checkpoint")
    return state[min(linears, key=lambda k: int(k.split(".")[1]))].shape


def _detect_stage_b_pool(feature_dim: int, cfg: DictConfig) -> str:
    """Infer the right GroupActivityModel pool mode for a saved checkpoint.

    Old (pre-concat-pool) checkpoints have a classifier first-layer Linear of
    shape ``(hidden_dim, feature_dim)``; new ones have
    ``(hidden_dim, 2 * feature_dim)``. ``_build_model`` calls this *after* the
    state_dict has been read at the call site (see ``_load_checkpoint``), but
    that wouldn't work — we'd have to build the model before loading. So we
    open the checkpoint here, peek at the saved shape, and decide.

    Falls back to ``cfg.stage_b.pool`` (or ``"concat"``) when the checkpoint
    can't be found yet — that path is hit only for callers that pre-build a
    model with no checkpoint context, which evaluate.py doesn't do.

    Returns
    -------
    str
        ``"max"`` (legacy single-pool), or whatever ``cfg.stage_b.pool``
        specifies (``"max"`` / ``"mean"`` / ``"concat"``).
    """
    fname = _PENDING_CKPT.get("filename")
    fallback = cfg.stage_b.get("pool", "concat")
    if fname is None:
        return fallback

    from configs.path_config import MODEL_SAVE_DIR

    try:
        ckpt = torch.load(MODEL_SAVE_DIR / fname, map_location="cpu", weights_only=False)
        saved_in = _first_classifier_linear(ckpt["model_state_dict"])[1]
    except (FileNotFoundError, KeyError):
        return fallback

    if saved_in == feature_dim:
        # Legacy single-pool checkpoint (max-only was the default at save time).
        print(
            f"  ⓘ Detected legacy single-pool Stage B checkpoint "
            f"(classifier_in={saved_in} = feature_dim). Using pool='max'."
        )
        return "max"
    if saved_in == 2 * feature_dim:
        print(
            f"  ⓘ Detected concat-pool Stage B checkpoint "
            f"(classifier_in={saved_in} = 2·feature_dim). Using pool='concat'."
        )
        return "concat"

    # Unknown shape — fall back to YAML and let load_state_dict surface a clear error.
    print(
        f"  ⚠ Unexpected classifier_in={saved_in} for feature_dim={feature_dim}; "
        f"falling back to cfg.stage_b.pool='{fallback}'."
    )
    return fallback


# Module-global passing the in-flight checkpoint filename to the model builder
# without changing the public _build_model signature. Set inside `evaluate()`
# just before _build_model is called; consulted by the checkpoint-shape
# detectors (_detect_stage_b_pool, _detect_lstm_shape).
_PENDING_CKPT: dict[str, str | None] = {"filename": None}


def _detect_lstm_shape(cfg: DictConfig) -> tuple[int, int]:
    """Infer (hidden_dim, num_layers) of a saved TemporalImageClassifier.

    Guards against config drift: if baseline4.yaml was edited after training
    (e.g. ``lstm.num_layers`` 1 → 2), building from the YAML alone would make
    ``load_state_dict`` fail. The saved LSTM weights carry the truth:
    ``lstm.weight_ih_l0`` has shape ``(4·hidden, input)`` and a key
    ``lstm.weight_ih_l{k}`` exists per layer k.
    """
    fallback = (cfg.lstm.hidden_dim, cfg.lstm.num_layers)
    fname = _PENDING_CKPT.get("filename")
    if fname is None:
        return fallback

    from configs.path_config import MODEL_SAVE_DIR

    try:
        ckpt = torch.load(MODEL_SAVE_DIR / fname, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        # baseline4 stores the LSTM at top level; baseline5's Stage-B model
        # nests it inside the frozen Stage-A module ("person.lstm.").
        prefix = "lstm." if "lstm.weight_ih_l0" in state else "person.lstm."
        hidden = state[f"{prefix}weight_ih_l0"].shape[0] // 4
        layers = 1 + max(
            (int(k.split("_l")[-1]) for k in state if k.startswith(f"{prefix}weight_ih_l")),
        )
    except (FileNotFoundError, KeyError, ValueError):
        return fallback

    if (hidden, layers) != fallback:
        print(
            f"  ⓘ Checkpoint LSTM shape (hidden={hidden}, layers={layers}) "
            f"overrides cfg (hidden={fallback[0]}, layers={fallback[1]})."
        )
    return hidden, layers


def _detect_b5_head(lstm_hidden: int, cfg: DictConfig) -> tuple[str, int]:
    """Infer baseline5's (pool mode, MLP hidden width) from the checkpoint.

    The classifier's first Linear has shape ``(hidden_dim, classifier_in)`` where
    ``classifier_in`` is ``lstm_hidden`` for max/mean pooling and
    ``2·lstm_hidden`` for concat. max and mean share a width, so between
    those two the YAML value is trusted.
    """
    stage_b = cfg.get("stage_b")
    fb_pool = stage_b.get("pool", "max") if stage_b is not None else cfg.get("pool", "max")
    fb_hidden = stage_b.get("hidden_dim", 256) if stage_b is not None else 256
    fname = _PENDING_CKPT.get("filename")
    if fname is None:
        return fb_pool, fb_hidden

    from configs.path_config import MODEL_SAVE_DIR

    try:
        ckpt = torch.load(MODEL_SAVE_DIR / fname, map_location="cpu", weights_only=False)
        hidden_dim, saved_in = _first_classifier_linear(ckpt["model_state_dict"])
    except (FileNotFoundError, KeyError):
        return fb_pool, fb_hidden

    pool = fb_pool
    if saved_in == 2 * lstm_hidden and fb_pool != "concat":
        print("  ⓘ Checkpoint classifier width = 2·lstm_hidden — using pool='concat'.")
        pool = "concat"
    elif saved_in == lstm_hidden and fb_pool == "concat":
        print("  ⓘ Checkpoint classifier width = lstm_hidden — using pool='max'.")
        pool = "max"

    if hidden_dim != fb_hidden:
        print(f"  ⓘ Checkpoint MLP hidden_dim={hidden_dim} overrides cfg ({fb_hidden}).")
    return pool, int(hidden_dim)


def _build_model(baseline_name: str, cfg: DictConfig) -> nn.Module:
    """Instantiate the correct model architecture for *baseline_name*.

    This function is the single place to extend when adding new baselines.
    The model is returned uninitialized — ``_load_checkpoint`` will restore
    the trained weights from the saved state_dict.
    """
    if baseline_name == "baseline1":
        from models.baseline1 import Model as Baseline1Model

        return Baseline1Model(
            num_classes=NUM_GROUP_ACTIVITIES,
            backbone_name=cfg.model.name,
            dropout=cfg.model.get("dropout", 0.0),
        )

    if baseline_name == "baseline3":
        # baseline3 evaluates the Stage B group-activity model. It's a
        # GroupActivityModel that wraps a PersonActionResNet whose fc is
        # replaced by Identity at construction. The saved Stage B checkpoint
        # restores both the backbone weights and the MLP classifier head.
        #
        # We honor cfg.stage_b.pool by default, but old checkpoints saved
        # before the concat-pool change have a Linear(feature_dim, …) head
        # rather than Linear(2·feature_dim, …). We peek at the saved
        # classifier.0.weight shape and force pool="max" when it matches the
        # legacy shape — that's the only post-concat pool layout with the
        # same input dim as the legacy max-only head.
        from models.baseline3 import GroupActivityModel, PersonActionResNet

        person = PersonActionResNet(
            num_classes=NUM_PERSON_ACTIONS,
            backbone_name=cfg.model.name,
            pretrained=False,
        )
        pool = _detect_stage_b_pool(person.feature_dim, cfg)
        return GroupActivityModel(
            person_model=person,
            num_classes=NUM_GROUP_ACTIVITIES,
            hidden_dim=cfg.stage_b.hidden_dim,
            dropout=cfg.stage_b.get("dropout", 0.4),
            pool=pool,
        )

    if baseline_name == "baseline4":
        # Temporal full-image classifier: frozen extractor → LSTM → head.
        # Build with checkpoint=None (ImageNet init) — _load_checkpoint then
        # restores EVERYTHING from the saved baseline4 state_dict, including
        # the frozen extractor weights, so baseline1's checkpoint is not
        # needed at evaluation time. LSTM shape is read from the checkpoint
        # to survive later YAML edits.
        from models.baseline4 import TemporalImageClassifier

        lstm_hidden, lstm_layers = _detect_lstm_shape(cfg)
        return TemporalImageClassifier(
            num_classes=NUM_GROUP_ACTIVITIES,
            backbone_name=cfg.model.name,
            checkpoint='baseline1_run2.pt',
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=cfg.get("dropout", 0.3),
        )

    if baseline_name == "baseline5":
        # Two-stage temporal person model: evaluation scores the Stage-B
        # group classifier (checkpoint = baseline5_stage_b_runN.pt), whose
        # state dict contains the frozen Stage-A model under "person.*".
        # Built with checkpoint=None; _load_checkpoint restores everything.
        from models.baseline5 import GroupTemporalClassifier, PersonTemporalLSTM

        lstm_hidden, lstm_layers = _detect_lstm_shape(cfg)
        pool, head_hidden = _detect_b5_head(lstm_hidden, cfg)
        person = PersonTemporalLSTM(
            num_actions=NUM_PERSON_ACTIONS,
            backbone_name=cfg.model.name,
            checkpoint=None,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=cfg.get("dropout", 0.3),
            # Skip the ImageNet init — _load_checkpoint restores every
            # weight (incl. the extractor backbone) from the Stage-B ckpt.
            pretrained_backbone=False,
        )
        return GroupTemporalClassifier(
            person_model=person,
            num_classes=NUM_GROUP_ACTIVITIES,
            hidden_dim=head_hidden,
            dropout=cfg.stage_b.get("dropout", 0.3),
            pool=pool,
        )

    if baseline_name == "baseline6":
        # Scene-level temporal model: evaluation scores the Stage-B group
        # classifier (checkpoint = baseline6_stage_b_runN.pt); its state dict
        # nests the Stage-A scene model under "person.*". Architecture details
        # (LSTM hidden/layers, frame count T, pool mode, MLP width) are read
        # from the checkpoint via baseline6's own inference helpers, so the
        # YAML can drift after training without breaking reloads.
        from models.baseline6 import (
            GroupTemporalClassifier,
            PersonTemporalLSTM,
            _checkpoint_state,
            _group_dims,
            _person_dims,
        )

        cfg_pool = cfg.get("pool", "max")
        try:
            state = _checkpoint_state(_PENDING_CKPT["filename"])
            lstm_hidden, lstm_layers, T, pool = _person_dims(
                state, prefix="person.", cfg_pool=cfg_pool,
            )
            head_hidden = _group_dims(state)
            print(
                f"  ⓘ Checkpoint architecture: LSTM {lstm_hidden}×{lstm_layers}, "
                f"T={T}, pool='{pool}', MLP hidden={head_hidden}."
            )
        except (FileNotFoundError, KeyError, TypeError):
            lstm_hidden, lstm_layers = cfg.lstm.hidden_dim, cfg.lstm.num_layers
            T, pool = cfg.get("n_frames", 9), cfg_pool
            head_hidden = cfg.stage_b.get("hidden_dim", 512)

        person = PersonTemporalLSTM(
            num_actions=NUM_PERSON_ACTIONS,
            backbone_name=cfg.model.name,
            checkpoint=None,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=cfg.get("dropout", 0.3),
            # Skip the ImageNet init — _load_checkpoint restores every
            # weight (incl. the extractor backbone) from the Stage-B ckpt.
            pretrained_backbone=False,
            pool=pool,
            T=T,
        )
        return GroupTemporalClassifier(
            person_model=person,
            num_classes=NUM_GROUP_ACTIVITIES,
            hidden_dim=head_hidden,
            dropout=cfg.stage_b.get("dropout", 0.3),
        )

    if baseline_name == "baseline7":
        # Hierarchical two-LSTM model: evaluation scores the Stage-B group
        # classifier (checkpoint = baseline7_stage_b_runN.pt); its state dict
        # nests the Stage-A player model under "person.*". Architecture details
        # (LSTM 1 hidden/layers, LSTM 2 hidden, frame count T, pool mode, MLP
        # width) are read from the checkpoint via baseline7's own inference
        # helpers, so the YAML can drift after training without breaking reloads.
        from models.baseline7 import (
            GroupTemporalClassifier,
            PersonTemporalLSTM,
            _checkpoint_state,
            _group_dims,
            _person_dims,
        )

        cfg_pool = cfg.get("pool", "max")
        try:
            state = _checkpoint_state(_PENDING_CKPT["filename"])
            lstm1_hidden, lstm1_layers = _person_dims(state, prefix="person.")
            lstm2_hidden, pool, T, head_hidden = _group_dims(state, cfg_pool=cfg_pool)
            print(
                f"  ⓘ Checkpoint architecture: LSTM1 {lstm1_hidden}×{lstm1_layers}, "
                f"LSTM2 {lstm2_hidden}, T={T}, pool='{pool}', MLP hidden={head_hidden}."
            )
        except (FileNotFoundError, KeyError, TypeError):
            lstm1_hidden, lstm1_layers = cfg.lstm1.hidden_dim, cfg.lstm1.num_layers
            lstm2_hidden = cfg.lstm2.hidden_dim
            T, pool = cfg.get("n_frames", 9), cfg_pool
            head_hidden = cfg.stage_b.get("hidden_dim", 512)

        person = PersonTemporalLSTM(
            num_actions=NUM_PERSON_ACTIONS,
            backbone_name=cfg.model.name,
            checkpoint=None,
            lstm_hidden=lstm1_hidden,
            lstm_layers=lstm1_layers,
            dropout=cfg.get("dropout", 0.3),
            # Skip the ImageNet init — _load_checkpoint restores every
            # weight (incl. the extractor backbone) from the Stage-B ckpt.
            pretrained_backbone=False,
        )
        return GroupTemporalClassifier(
            person_model=person,
            num_classes=NUM_GROUP_ACTIVITIES,
            lstm2_hidden=lstm2_hidden,
            pool=pool,
            T=T,
            hidden_dim=head_hidden,
            dropout=cfg.stage_b.get("dropout", 0.3),
        )

    if baseline_name == "baseline8":
        # Team-split variant of baseline7: same hierarchical model + skips, but
        # LSTM 2's input is 2× wider (two team vectors concatenated). Its own
        # _group_dims recovers the pool from that doubled width. The Stage-B
        # checkpoint nests the player model under "person.*".
        from models.baseline8 import (
            GroupTemporalClassifier,
            PersonTemporalLSTM,
            _checkpoint_state,
            _group_dims,
            _person_dims,
        )

        cfg_pool = cfg.get("pool", "max")
        try:
            state = _checkpoint_state(_PENDING_CKPT["filename"])
            lstm1_hidden, lstm1_layers = _person_dims(state, prefix="person.")
            lstm2_hidden, pool, T, head_hidden = _group_dims(state, cfg_pool=cfg_pool)
            print(
                f"  ⓘ Checkpoint architecture: LSTM1 {lstm1_hidden}×{lstm1_layers}, "
                f"LSTM2 {lstm2_hidden}, T={T}, pool='{pool}' (team-split), MLP hidden={head_hidden}."
            )
        except (FileNotFoundError, KeyError, TypeError):
            lstm1_hidden, lstm1_layers = cfg.lstm1.hidden_dim, cfg.lstm1.num_layers
            lstm2_hidden = cfg.lstm2.hidden_dim
            T, pool = cfg.get("n_frames", 9), cfg_pool
            head_hidden = cfg.stage_b.get("hidden_dim", 512)

        person = PersonTemporalLSTM(
            num_actions=NUM_PERSON_ACTIONS,
            backbone_name=cfg.model.name,
            checkpoint=None,
            lstm_hidden=lstm1_hidden,
            lstm_layers=lstm1_layers,
            dropout=cfg.get("dropout", 0.3),
            pretrained_backbone=False,
        )
        return GroupTemporalClassifier(
            person_model=person,
            num_classes=NUM_GROUP_ACTIVITIES,
            lstm2_hidden=lstm2_hidden,
            pool=pool,
            T=T,
            hidden_dim=head_hidden,
            dropout=cfg.stage_b.get("dropout", 0.3),
        )

    if baseline_name in B10_MODELS:
        from importlib import import_module

        from models.baseline10_common import build_model, build_person

        model_cls = getattr(import_module(f"models.{baseline_name}"), B10_MODELS[baseline_name])
        person = build_person(_PENDING_CKPT["filename"], cfg, prefix="person.")
        return build_model(model_cls, person, cfg)

    raise ValueError(
        f"Evaluation not implemented for baseline: '{baseline_name}'. "
        "Supported: baseline1, baseline3, baseline4, baseline5, baseline6, "
        "baseline7, baseline8, baseline10a, baseline10b, baseline10c."
    )


def _dataset_kwargs_for(baseline_name: str, cfg: DictConfig) -> dict[str, Any]:
    """Return the ``VolleyballDataset`` keyword arguments for *baseline_name*."""
    if baseline_name == "baseline1":
        return {"full_image": True, "n_frames": 1}

    if baseline_name == "baseline3":
        return {"full_image": False, "crop": True, "n_frames": 1}

    if baseline_name == "baseline4":
        return {"full_image": True, "n_frames": cfg.get("n_frames", 9)}

    if baseline_name in ("baseline5", "baseline6", "baseline7"):
        return {"full_image": False, "crop": True, "n_frames": cfg.get("n_frames", 9)}

    if baseline_name == "baseline8" or baseline_name in B10_MODELS:
        # Team-split pooling needs team_ids → build the loader in team mode.
        return {"full_image": False, "crop": True,
                "n_frames": cfg.get("n_frames", 9), "with_teams": True}

    raise ValueError(
        f"Dataset config not defined for baseline: '{baseline_name}'. "
        "Supported: baseline1, baseline3, baseline4, baseline5, baseline6, "
        "baseline7, baseline8, baseline10a, baseline10b, baseline10c."
    )


def _batch_unpack_for(baseline_name: str) -> BatchUnpack:
    """Return the batch_unpack callable wired to *baseline_name*'s forward signature.

    Backward-compat default (anything not registered here): assume the legacy
    ``(data, target)`` 2-tuple batch contract with single-input
    ``model(data)`` — matches baseline1.
    """
    if baseline_name == "baseline3":
        # Reuse Stage B's exact unpacker — same contract as training time, so
        # the model sees identical inputs and there's no chance of drift.
        from models.baseline3 import stage_b_unpack

        return stage_b_unpack

    if baseline_name == "baseline5":
        from models.baseline5 import temporal_crop_unpack

        return temporal_crop_unpack

    if baseline_name == "baseline6":
        # Same 4-tuple crop contract as baseline5, but baseline6's forward
        # takes (crops, masks) with per-frame pooling done inside the model.
        from models.baseline6 import temporal_crop_unpack

        return temporal_crop_unpack

    if baseline_name == "baseline7":
        # Same (crops, masks) → group_labels contract as baseline6; player
        # LSTM 1, per-frame pooling, and scene LSTM 2 all live in the model.
        from models.baseline7 import temporal_crop_unpack

        return temporal_crop_unpack

    if baseline_name == "baseline8" or baseline_name in B10_MODELS:
        # Team-split: forwards (crops, masks, team_ids); the 5-tuple team-mode
        # batch is required (temporal_crop_unpack here aliases group_team).
        from models.baseline8 import temporal_crop_unpack

        return temporal_crop_unpack

    # Default: legacy 2-tuple ``(data, target)`` → ``model(data)``.
    # Covers baseline1 (single frame) and baseline4 (frame sequence) — both
    # use full-image mode whose collate emits plain (images, labels) batches.
    def _default(batch):
        if not batch or len(batch) < 2:
            return None
        return (batch[0],), batch[1]

    return _default


# ═════════════════════════════════════════════════════════════════════════════
# 2. Data Loading
# ═════════════════════════════════════════════════════════════════════════════


def _build_test_loader(
    cfg: DictConfig,
    dataset_kwargs: dict[str, Any],
    batch_size: int | None = None,
) -> DataLoader:
    """Build and return the test-split ``DataLoader``.

    ``batch_size`` overrides the config's value when given — eval VRAM needs
    differ from training's (no gradient accumulation shrinks the per-step
    footprint here), so the right eval batch is not the training batch.
    """
    transforms_dict = build_transforms(cfg)

    test_dataset = VolleyballDataset(
        mode="test",
        transform=transforms_dict["test"],
        **dataset_kwargs,
    )
    return DataLoader(
        test_dataset,
        batch_size=batch_size or cfg.get("batch_size", 64),
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=False,
    )


# ═════════════════════════════════════════════════════════════════════════════
# 3. Checkpoint Loading
# ═════════════════════════════════════════════════════════════════════════════


def _load_checkpoint(
    model: nn.Module, filename: str, device: torch.device
) -> nn.Module:
    """Load saved weights into *model*, move to *device*, and set eval mode."""
    print(f"Loading checkpoint '{filename}' ...")
    try:
        model, _, _, _, _ = load_model(filename, model)
    except Exception as exc:
        print(f"Error loading model: {exc}")
        print(
            "Make sure the filename is correct (e.g. 'baseline1_run1.pt') "
            "and it exists in your saved_models/ folder."
        )
        sys.exit(1)

    model.to(device)
    model.eval()
    return model


# ═════════════════════════════════════════════════════════════════════════════
# 4. Inference
# ═════════════════════════════════════════════════════════════════════════════


def _run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    batch_unpack: BatchUnpack | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and return ``(y_true, y_pred, y_score)``.

    Parameters
    ----------
    model, loader, device
        Standard PyTorch inference setup.
    batch_unpack : BatchUnpack, optional
        Callable mapping a raw batch to ``(model_inputs_tuple, target)``.
        When ``None`` (default), falls back to the legacy 2-tuple contract
        ``(data, target)`` → ``model(data)`` — same behavior as the previous
        ``_unpack_batch`` for ``len(batch) == 2``. Crop-mode baselines must
        pass an unpacker that surfaces the mask alongside ``crops``.

    Returns
    -------
    (y_true, y_pred, y_score)
        Arrays of shape (N,), (N,), and (N, num_classes) respectively.
        ``y_score`` is the softmax over output logits, used by the PR-AUC
        and mAP plots.
    """
    if batch_unpack is None:
        def batch_unpack(b):
            if not b or len(b) < 2:
                return None
            return (b[0],), b[1]

    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    y_score_all: list[np.ndarray] = []

    print(f"\nEvaluating on {device} ...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            if not batch:
                continue
            unpacked = batch_unpack(batch)
            if unpacked is None:
                continue
            inputs, target = unpacked
            if not isinstance(inputs, tuple):
                inputs = (inputs,)
            if target.numel() == 0:
                continue

            inputs = tuple(t.to(device) for t in inputs)

            output = model(*inputs)
            probs = F.softmax(output, dim=1)
            preds = output.argmax(dim=1)

            y_true_all.extend(target.cpu().numpy())
            y_pred_all.extend(preds.cpu().numpy())
            y_score_all.extend(probs.cpu().numpy())

    return (
        np.array(y_true_all),
        np.array(y_pred_all),
        np.array(y_score_all),
    )


# ═════════════════════════════════════════════════════════════════════════════
# 4b. Ultralytics Classification Inference (Baseline 9)
# ═════════════════════════════════════════════════════════════════════════════
#
# B9 is the odd one out: Ultralytics owns its training loop, its checkpoint is
# a YOLO classifier rather than one of our ``nn.Module`` builds, and its data
# is the ImageFolder tree ``utils.yolo_export`` writes — not VolleyballDataset.
# So the model/loader factory above cannot serve it. Everything downstream is
# shared: this produces the same ``(y_true, y_pred, y_score)`` triple as
# :func:`_run_inference`, in the project's class order, and hands it to the
# same :func:`_generate_plots`.


def _resolve_yolo_weights(model_filename: str) -> Path:
    """
    Locate B9's checkpoint.

    Accepts an absolute/relative path to a ``.pt`` file, or a bare filename to
    look up in B9's Ultralytics run directory (``PROJECT/RUN_NAME/weights/``),
    which is where ``models/baseline9.py`` writes ``best.pt`` / ``last.pt``.
    """
    from models.baseline9 import PROJECT, RUN_NAME

    candidate = Path(model_filename)
    if candidate.is_file():
        return candidate

    weights_dir = PROJECT / RUN_NAME / "weights"
    candidate = weights_dir / (Path(model_filename).name or "best.pt")
    if not candidate.is_file():
        raise SystemExit(
            f"Checkpoint not found: {candidate}\n"
            "Train it first (`python models/baseline9.py`), or pass a full path "
            "with --model.",
        )
    return candidate


def _aggregate_by_clip(
    paths: list[str],
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse per-frame B9 predictions into one prediction per clip.

    The exported frames are named ``<video>_<clip>_<frame>.jpg``, so the
    first two underscore-separated fields identify the clip. All frames of
    a clip share one label, which makes this scoring directly comparable
    to B1-B8 (which predict once per clip).

    Parameters
    ----------
    paths : list[str]
        Frame file paths, aligned row-for-row with ``y_true``/``y_score``.
    y_true : np.ndarray
        Per-frame labels, shape ``(N,)``.
    y_score : np.ndarray
        Per-frame softmax scores, shape ``(N, C)``.
    method : {"mean", "vote"}
        ``"mean"`` averages the softmax over the clip's frames;
        ``"vote"`` takes the majority class (ties go to the lower index),
        and its returned scores are the vote fractions.

    Returns
    -------
    (y_true, y_pred, y_score)
        Clip-level arrays, one row per clip, in sorted clip-key order.
    """
    if method not in ("mean", "vote"):
        raise ValueError(f"method must be 'mean' or 'vote', got {method!r}")

    keys = np.array(["_".join(Path(p).stem.split("_")[:2]) for p in paths])
    num_classes = y_score.shape[1]

    clip_true, clip_score = [], []
    for key in np.unique(keys):
        rows = np.flatnonzero(keys == key)
        labels = np.unique(y_true[rows])
        if len(labels) != 1:
            raise ValueError(f"Clip {key} has mixed labels {labels.tolist()}")
        clip_true.append(labels[0])
        if method == "mean":
            clip_score.append(y_score[rows].mean(axis=0))
        else:
            votes = np.bincount(y_score[rows].argmax(axis=1), minlength=num_classes)
            clip_score.append(votes / len(rows))

    clip_score = np.stack(clip_score)
    return np.array(clip_true), clip_score.argmax(axis=1), clip_score


def _yolo_cls_inference(
    weights: Path,
    device: torch.device,
    *,
    batch_size: int,
    clip_level: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run B9's YOLO classifier over the exported test split.

    ``clip_level`` (``"mean"`` or ``"vote"``) aggregates the per-frame
    predictions into one per clip via :func:`_aggregate_by_clip`; ``None``
    keeps the per-frame contract.

    Returns
    -------
    (y_true, y_pred, y_score)
        Same contract as :func:`_run_inference` — and, importantly, in the
        project's class order (``configs.labels.GROUP_ACTIVITY_TO_IDX``), not
        Ultralytics' alphabetical ImageFolder order, so B9's plots line up
        class-for-class with every other baseline's.
    """
    from ultralytics import YOLO  # ty:ignore[import]
    from ultralytics.cfg import get_cfg  # ty:ignore[import]
    from ultralytics.data.dataset import ClassificationDataset  # ty:ignore[import]

    from configs.labels import GROUP_ACTIVITY_TO_IDX
    from models.baseline9 import DATA_ROOT, IMG_SIZE

    test_root = DATA_ROOT / "test"
    if not test_root.is_dir():
        raise SystemExit(
            f"Exported test split not found: {test_root}\n"
            "Export it first: python -m utils.yolo_export",
        )

    # augment=False → Ultralytics' eval transform (resize + center crop), the
    # exact preprocessing model.val() uses, so these numbers match training's.
    args = get_cfg(overrides={"imgsz": IMG_SIZE, "fraction": 1.0})
    dataset = ClassificationDataset(
        root=str(test_root), args=args, augment=False, prefix="test",
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # ImageFolder indexes classes alphabetically; remap[folder_idx] = project_idx.
    folder_names = [
        name for name, _ in sorted(dataset.base.class_to_idx.items(), key=lambda kv: kv[1])
    ]
    remap = np.array([GROUP_ACTIVITY_TO_IDX[name] for name in folder_names])
    column_order = np.argsort(remap)  # folder columns, ordered by project index

    net = YOLO(str(weights)).model.to(device).eval().float()

    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []
    y_score_all: list[np.ndarray] = []

    print(f"\nEvaluating {weights.name} on {device} over {len(dataset)} test images ...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            output = net(batch["img"].to(device))
            if isinstance(output, (list, tuple)):
                output = output[0]
            probs = F.softmax(output.float(), dim=1).cpu().numpy()

            y_true_all.append(remap[batch["cls"].numpy()])
            y_pred_all.append(remap[probs.argmax(axis=1)])
            y_score_all.append(probs[:, column_order])

    y_true_f = np.concatenate(y_true_all)
    y_pred_f = np.concatenate(y_pred_all)
    y_score_f = np.concatenate(y_score_all)

    if clip_level is None:
        return y_true_f, y_pred_f, y_score_f

    # shuffle=False, so dataset.samples is row-aligned with the arrays above.
    paths = [sample[0] for sample in dataset.samples]
    return _aggregate_by_clip(paths, y_true_f, y_score_f, method=clip_level)


# ═════════════════════════════════════════════════════════════════════════════
# 5. Plot Generation
# ═════════════════════════════════════════════════════════════════════════════


def _generate_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    class_names: list[str],
    baseline_name: str,
) -> None:
    """Generate and save all evaluation plots."""
    print("\nGenerating plots ...")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, baseline=baseline_name)
    print("  ✓ Confusion matrix")

    plot_classification_report(y_true, y_pred, class_names, baseline=baseline_name)
    print("  ✓ Classification report")

    plot_precision_recall_auc(y_true, y_score, class_names, baseline=baseline_name)
    print("  ✓ Precision-Recall AUC curves")

    plot_map_f1(y_true, y_score, y_pred, class_names, baseline=baseline_name)
    print("  ✓ mAP & F1 bar chart")


# ═════════════════════════════════════════════════════════════════════════════
# 6. Public Entry Point
# ═════════════════════════════════════════════════════════════════════════════


def evaluate(
    model_filename: str,
    baseline_name: str,
    device: str = "cuda",
    batch_size: int | None = None,
    clip_level: str | None = None,
) -> None:
    """Evaluate a saved checkpoint and generate all metric plots.

    Parameters
    ----------
    model_filename : str
        Filename of the saved checkpoint (e.g. ``"baseline1_run1.pt"``).
    baseline_name : str
        Baseline identifier — used to select the model architecture,
        load the matching Hydra config, and name the output sub-folder
        under ``plots/``.
    device : str
        ``"cuda"`` or ``"cpu"``. Defaults to ``"cuda"``, which (via
        ``get_device``) still falls back to CPU when no working GPU
        exists; pass ``"cpu"`` to force CPU even when a GPU is present.
    batch_size : int or None
        Test-loader batch size; ``None`` (default) uses the baseline
        config's value. Lower it when eval OOMs on the available GPU.
    clip_level : {"mean", "vote"} or None
        B9 only. Aggregate its per-frame predictions to one per clip (mean
        softmax or majority vote) so it is scored like B1-B8. Plots go to
        ``plots/baseline9_clip_<method>/``; ``None`` keeps per-frame scoring.
    """
    device = get_device(device)

    # B9 has no Hydra config, no VolleyballDataset loader and no nn.Module
    # build — only the plots are shared, so it branches out before all three.
    if baseline_name == "baseline9":
        y_true, y_pred, y_score = _yolo_cls_inference(
            _resolve_yolo_weights(model_filename),
            device,
            batch_size=batch_size or 64,
            clip_level=clip_level,
        )
        out_name = baseline_name if clip_level is None else f"{baseline_name}_clip_{clip_level}"
        if clip_level is not None:
            acc = float((y_true == y_pred).mean())
            f1 = f1_score(y_true, y_pred, average="macro")
            # NLL of the averaged probability — NOT comparable to B1-B8's
            # cross-entropy, so it is shown only for "mean" and labelled.
            nll = (
                float(-np.log(np.clip(y_score[np.arange(len(y_true)), y_true], 1e-12, None)).mean())
                if clip_level == "mean" else float("nan")
            )
            print(
                f"\nClip-level ({clip_level}) over {len(y_true)} clips: "
                f"acc={acc:.4f}  macro-F1={f1:.4f}  mean-prob NLL={nll:.4f}"
            )
        _generate_plots(y_true, y_pred, y_score, CLASS_NAMES, out_name)
        print(f"\n✓ Done! All plots saved to 'plots/{out_name}/'.")
        return

    # ── Config ────────────────────────────────────────────────────────
    configs_dir = str(BASE_DIR / "configs")
    with initialize_config_dir(version_base=None, config_dir=configs_dir):
        cfg = compose(config_name=baseline_name)

    # ── Pipeline ──────────────────────────────────────────────────────
    # Surface the checkpoint name to the builder so architecture details can
    # be auto-detected from the saved shapes (baseline3's pool mode,
    # baseline4's LSTM hidden/layers) instead of trusting a possibly-edited
    # YAML.
    _PENDING_CKPT["filename"] = model_filename
    try:
        model = _build_model(baseline_name, cfg)
    finally:
        _PENDING_CKPT["filename"] = None

    dataset_kwargs = _dataset_kwargs_for(baseline_name, cfg)
    batch_unpack = _batch_unpack_for(baseline_name)
    test_loader = _build_test_loader(cfg, dataset_kwargs, batch_size=batch_size)

    model = _load_checkpoint(model, model_filename, device)

    y_true, y_pred, y_score = _run_inference(
        model, test_loader, device, batch_unpack=batch_unpack,
    )

    _generate_plots(y_true, y_pred, y_score, CLASS_NAMES, baseline_name)

    print(
        f"\n✓ Done! All plots saved to 'plots/{baseline_name}/'."
    )


# ═════════════════════════════════════════════════════════════════════════════
# 7. CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a saved model and plot all metrics.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Filename of the saved model (e.g. 'baseline1_run1.pt')",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="baseline1",
        help="Baseline identifier (defaults to 'baseline1')",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Compute device: 'cuda' (default; falls back to CPU if no "
             "working GPU) or 'cpu' to force CPU evaluation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Test-loader batch size (default: the baseline config's value). "
             "Lower it if evaluation runs out of GPU memory.",
    )
    parser.add_argument(
        "--clip-level",
        type=str,
        default=None,
        choices=["mean", "vote"],
        help="baseline9 only: aggregate per-frame predictions to one per clip "
             "(mean softmax or majority vote) to match B1-B8's scoring.",
    )
    args = parser.parse_args()

    evaluate(
        args.model,
        args.baseline,
        device=args.device,
        batch_size=args.batch_size,
        clip_level=args.clip_level,
    )
