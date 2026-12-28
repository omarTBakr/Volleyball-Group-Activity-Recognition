# Volleyball Group Activity Recognition

A deep learning pipeline for **group activity recognition** in volleyball videos, based on the [CVPR 2016 paper](https://www.cs.sfu.ca/~mori/research/papers/ibrahim-cvpr16.pdf) by Mostafa S. Ibrahim et al.

[![Demo: B8 in the local FastAPI UI, then the Hugging Face Space](reports/demo/demo.gif)](reports/demo/demo_video.mp4)

B8 (the deployed model) predicting held-out validation clips in the local FastAPI UI, then in the public Hugging Face Space. Click the animation for the MP4; details in [Demo](#demo).

---

## At a Glance

- **Dataset**: 55 volleyball videos, 4,830 clips, two annotation levels — 8 group activities (scene-level) and 9 person actions (player-level).
- **Baselines**: 7 progressively complex models (B1 and B3–B8; the paper's B2 is skipped) sharing one data loader, training driver, and evaluator — **all complete with results.** The B9 control below makes eight. B8 (the full hierarchical model + team-split pooling) is the best of them, and clears the CVPR-2016 paper's 81.9%.
- **Extension**: **B10** puts attention on top of the trained B8. Self-attention between the players (B10 A) gives the best result in the project, **88.3%** in its best run: see [Baseline 10](#baseline-10--attention-on-top-of-b8).
- **Control experiment**: **B9** throws the whole hierarchy away — one YOLO26-x classifier on the raw frame, no player boxes, no LSTMs, no person labels. It lands within ~7 points of B8 while using *none* of the player annotations, which is the most interesting result in the project: see [B1–B8 vs. B9](#b1b8-vs-b9--what-the-hierarchy-buys).
- **Stack**: PyTorch + Hydra config + TensorBoard logging; **SGD** (reported B1–B6 runs, B7 Stage B) and **AdamW** (B7 Stage A, B8, B10) optimizers; shared `Trainer` (one stage per call) and central batch unpackers; multi-GPU via `nn.DataParallel`; Kaggle dual-T4 ready.
- **Paper**: Ibrahim et al., *A Hierarchical Deep Temporal Model for Group Activity Recognition*, CVPR 2016 (+ journal extension, arXiv:1607.02643).
- **Full write-up**: [`reports/report.pdf`](reports/report.pdf) — the LaTeX report with per-baseline analysis and confusion-matrix figures (covers B1–B9).
- **Demo**: B8 served through a local FastAPI UI and a public Hugging Face Space; recordings in [Demo](#demo).

### Results Summary

| Baseline | Idea | Test Acc | Macro F1 | Test Loss |
|----------|------|---------:|---------:|----------:|
| B1 | Single middle frame → fine-tuned ResNet-50 | 62.60% | 0.630 | 1.42 |
| B3 | Person crops → frozen backbone → concat-pool → MLP | 60.73% | 0.589 | 1.09 |
| B4 | 9 frames → frozen B1 backbone → LSTM | 66.12% | 0.673 | 1.05 |
| B5 | Per-player LSTM → pool summaries → MLP | 66.34% | 0.619 | 0.97 |
| B6 | Pool players per frame → scene LSTM + skip Conv1d | 70.53% | 0.686 | 1.04 |
| B7 | Hierarchical: player LSTM₁ → pool per frame → scene LSTM₂ (+ skips) | 73.75% | 0.701 | 0.89 |
| B8 | B7 + team-split pooling (per-team, concat) | 85.64% | 0.855 | 0.51 |
| B9 (per frame) | *Control:* one YOLO26-x classifier on the raw frame — no boxes, no LSTM | 78.86%† | 0.802 | — |
| B9 (per clip) | Same checkpoint, 10 frames per clip combined by majority vote‡ | 80.33% | 0.817 | — |
| **B10 A** | **B8 + self-attention between the players§** | **88.33%** | **0.883** | **0.49** |
| B10 B | B8 with attention over the frames instead of LSTM₂ + Conv1d§ | 84.14% | 0.841 | 0.62 |
| B10 C | B8 with attention pooling instead of max ‖ mean§ | 86.84% | 0.865 | 0.56 |

**B10 A is the best model, and B8 the biggest single step** — team-split pooling adds **+11.9 accuracy / +0.154 macro-F1 over B7** and fixes the left/right confusion that limited every earlier model. Per-baseline architecture, hyperparameters, and analysis: [Baselines & Results](#baselines--results).

† B9 is scored **per frame** (13,370 test frames), the others **per clip** (1,337 test clips), and B9 reports no test loss (a standalone Ultralytics `val()` returns accuracy only). Its best run reached **83.17% / 0.846**; the 78.86% row is the run whose checkpoint and plots are on disk. See [Baseline 9](#baseline-9--one-model-no-player-annotations) for why the comparison is still worth making.

‡ The same run-3 checkpoint re-scored per clip with `--clip-level` (1,337 clips, same unit as B1–B8): majority vote **80.33% / 0.817**, mean-softmax **80.18% / 0.816**. No retraining; plots in `plots/baseline9_clip_vote/` and `plots/baseline9_clip_mean/`. The clip-level row is the like-for-like comparison with B8. Test loss is still unavailable: the mean-probability NLL (1.47) is not comparable to the other baselines' cross-entropy.

§ B10 A is the best run of 5 seeds; B and C are one seed each. B10 is scored on cached backbone features, where B8 itself scores **86.01% / 0.860**: that is the number to compare B10 with.

---

## Contents

- [Quick Start](#quick-start)
- [Baselines & Results](#baselines--results)
- [B1–B8 vs. B9 — What the Hierarchy Buys](#b1b8-vs-b9--what-the-hierarchy-buys)
- [Inference & API](#inference--api)
- [TensorBoard](#tensorboard)
- [Dataset](#dataset)
- [Data Pipeline & Loader](#data-pipeline--loader)
- [Project Structure](#project-structure)
- [References](#references)

---

## Quick Start

### 1. Install Dependencies

The project uses [`uv`](https://docs.astral.sh/uv/). Sync the environment from the lockfile:

```bash
uv sync
```

`uv run` (used throughout below) executes inside that environment automatically.

### 2. Prepare the Dataset (one-time)

```bash
# Step 1: build master JSON from detections + tracking and enrich with scene labels
uv run python -m src.json_parser

# Step 2: dump annotations to a pickle cache for fast metadata loading
uv run python -m src.pickle_dump

# Step 3: pack raw .jpg frames into a memory-mapped LMDB database
uv run python -m src.load_frames_into_lmdb
```

All three scripts are singletons — they skip work if the output already exists.

### 3. Verify the Loader

```bash
uv run python -m src.data.data_loader          # LMDB backend (local)
uv run python -m src.data.kaggle_data_loader   # disk backend (Kaggle / no LMDB)
```

Smoke-tests the dataset by pulling a few batches in full-image and crop mode. After (re)building the JSON/pickle, also verify that each clip's `scene_class` matches its own video's `annotations.txt` before training.

### 4. Train a Baseline

```bash
uv run python -m models.baseline1   # B1: Two-stage fine-tuned ResNet-50
uv run python -m models.baseline3   # B3: Person-then-group crop classifier
uv run python -m models.baseline4   # B4: Frozen B1 backbone → LSTM (needs baseline1_run2.pt)
uv run python -m models.baseline5   # B5: Per-player LSTM → pooled group head (needs baseline3_stage_a_run2.pt)
uv run python -m models.baseline6   # B6: Pooled-scene LSTM + skip Conv1d (needs baseline3_stage_a_run2.pt)
uv run python -m models.baseline7   # B7: Hierarchical LSTM₁→pool→LSTM₂ + skips (needs baseline3_stage_a_run2.pt)
uv run python -m models.baseline8   # B8: B7 + team-split pooling (needs baseline3_stage_a_run2.pt)
```

B10 starts from the trained B8 (`baseline8_stage_a_run1.pt` and `baseline8_stage_b_run1.pt`) and trains on cached backbone features (about 5 GB in `~/.cache/volleyball_b10`; set `VB_CACHE_DIR` to move it). Checkpoints are not stored in the repository, so train B8 first if you do not have them:

```bash
uv run python -m utils.cache_features        # once, shared by the three variants
uv run python -m models.baseline10a seed=44  # B10 A: attention between players (the best run)
uv run python -m models.baseline10b          # B10 B: attention over the frames
uv run python -m models.baseline10c          # B10 C: attention pooling
```

To use the best model without training, download the B10 A weights from the [v1.0.0 release](https://github.com/omarTBakr/Volleyball-Group-Activity-Recognition/releases/tag/v1.0.0):

```bash
gh release download v1.0.0 --repo omarTBakr/Volleyball-Group-Activity-Recognition --pattern '*.pt' --dir saved_models
```

B9 is not Hydra-driven and does not use `VolleyballDataset` — Ultralytics classification wants an ImageFolder tree, so it gets exported first, and the model scale / batch size are **measured** rather than guessed:

```bash
uv run python -m utils.yolo_export                                     # frames → <DataSet>/yolo_cls/{train,val,test}/<class>/
uv run python -m utils.yolo_probe --task classify --imgsz 224 --nc 8   # largest scale + batch this GPU can train
uv run python models/baseline9.py                                      # train (reads the probe report if MODEL/BATCH are blank)
```

Hyperparameters live in `configs/baseline{1,3,4,5,6,7,8,10,10a,10b,10c}.yaml` (Hydra). All baselines share `utils/trainer.py` (a `Trainer` that runs one stage per `run_stage` call — staged baselines call it 2–3 times) and the central batch unpackers in `src/data/unpackers.py`; the current code and configs use **AdamW**, but the reported B1–B6 runs and B7's Stage B were trained with SGD (see each baseline's table). Per-epoch metrics are written to `logs/<baseline>/runN.json` and a TensorBoard event file under `logs/<baseline>/tensorboard/runN/`.

### 5. Evaluate a Trained Checkpoint

```bash
uv run python -m utils.evaluate --model baseline1_run1.pt           --baseline baseline1
uv run python -m utils.evaluate --model baseline3_stage_b_run2.pt   --baseline baseline3
uv run python -m utils.evaluate --model baseline4_run2.pt           --baseline baseline4
uv run python -m utils.evaluate --model baseline5_stage_b_run4.pt   --baseline baseline5 --batch-size 4
uv run python -m utils.evaluate --model baseline6_stage_b_run2.pt   --baseline baseline6 --batch-size 4
uv run python -m utils.evaluate --model baseline7_stage_b_run3.pt   --baseline baseline7 --batch-size 4
uv run python -m utils.evaluate --model baseline8_stage_b_run1.pt   --baseline baseline8 --batch-size 4
uv run python -m utils.evaluate --model best.pt                     --baseline baseline9
uv run python -m utils.evaluate --model baseline10a_stage_b_run4.pt --baseline baseline10a --batch-size 4
uv run python -m utils.evaluate --model best.pt --baseline baseline9 --clip-level vote   # per-clip scoring (or: mean)
```

The `baseline9` target takes a different route through `utils/evaluate.py` — it has no Hydra config, its checkpoint is an Ultralytics classifier, and its data is the exported ImageFolder — but it produces the **same four plots in the same class order**, so B9's confusion matrix is directly comparable to B1–B8's. A bare filename (`best.pt`) is resolved under B9's run directory; pass a full path to plot a different run.

Produces confusion matrix, classification report, precision–recall curves, and mAP under `plots/<baseline>/`. `--device cpu` forces CPU; `--batch-size` overrides the config's batch (B5/B6 clips are 9×~12 crops each, so batch 4 is the 8 GB-GPU sweet spot). The evaluator **auto-detects saved architecture details** (pool mode, LSTM shape, head width, frame count) from the checkpoint's tensor shapes, so legacy checkpoints and post-training YAML edits both load without changes.

---

## Baselines & Results

The ladder is a designed ablation — each rung isolates one component (person crops, player-level time, scene-level time, team structure):

| Baseline | Status | Input | Temporal | Player-Level | Scene-Level |
|----------|--------|-------|----------|--------------|-------------|
| **B1** | ✅ Done | Middle frame (full) | ✗ | ✗ | Image classifier (8 classes) |
| **B3** | ✅ Done | Middle frame (crops) | ✗ | Crop classifier (9 classes) | Max+mean concat pool over players → MLP (8 classes) |
| **B4** | ✅ Done | 9 frames (full) | LSTM on frame features | ✗ | LSTM → 8 classes |
| **B5** | ✅ Done | 9 frames (crops) | LSTM per player | Max+mean concat pool over players | MLP (8 classes) |
| **B6** | ✅ Done | 9 frames (crops) | LSTM on pooled frames + skip Conv1d fusion | Max-pool per frame (frozen B3 features) | Conv1d summary → MLP (8 classes) |
| **B7** | ✅ Done | 9 frames (crops) | LSTM₁ per player (+ feature-axis skip) + LSTM₂ (+ time-axis skip/Conv1d) | Pool per frame | LSTM₂ → 8 classes |
| **B8** | ✅ Done | 9 frames (crops) | Same as B7 | **Team-split** pool per frame (per-team, concat) | LSTM₂ → 8 classes |
| **B10 A** | ✅ Done | 9 frames (crops) | Same as B8 | **Self-attention between players**, then team-split pool | Same as B8 |
| **B10 B** | ✅ Done | 9 frames (crops) | LSTM₁ per player + **attention over the frames** | Same as B8 | CLS token → 8 classes |
| **B10 C** | ✅ Done | 9 frames (crops) | Same as B8 | **Attention pooling** per team | Same as B8 |

Each baseline below follows the same template: **architecture → test metrics → analysis**, with hyperparameters and evaluation plots collapsed.

**Two-stage training** (B3, B5, B6, B7, B8). **Stage A** pretrains the model on the **9 person-action** labels — representation learning that teaches the backbone/LSTM what players are doing. **Stage B** freezes (or, from B6 on, first freezes then fine-tunes) that model and trains a group head on the **8 scene classes**; the person labels are a means, the scene classifier is the goal.

**Reading the network diagrams.** Each arrow is labelled with the shape of the tensor entering the next block. `B` = clips in the batch, `9` = frames per clip, `P` = player slots after padding (usually 12), `N` = real players in the batch. Blue: input/output · grey: frozen · yellow: pretrained, then fine-tuned · green: trained from scratch · white: no weights. B1, B4 and B9 have a single stage. Graphviz sources sit next to the images in `plots/architecture/`.

### Baseline 1 — Single-Frame Image Classifier

**Single frame, no persons, no time** — the floor of the ladder. Fine-tunes a **ResNet-50** on the middle frame of each clip to predict the 8 group activities. Training uses **two phases**: a linear probe (head-only) followed by **partial fine-tuning** (layer3/4 + head) with differential learning rates and cosine annealing.

**Network and tensor shapes**

<p align="center"><img src="plots/architecture/baseline1_shapes.png" width="320" alt="Baseline 1 network with the tensor shape at each step"></p>

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 1 architecture](plots/architecture/baseline1.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline1.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Backbone | ResNet-50 (pretrained) |
| Stage 1 (linear probe) | 10 epochs, lr = 1e-3 |
| Stage 2 (partial fine-tune: layer3/4 + head) | up to 100 epochs, backbone lr = 2.5e-4, head lr = 7.5e-4 |
| Batch Size | 16 (matched to B3 for comparability; LR linearly rescaled) |
| LR Scheduler | CosineAnnealingLR (T_max = 100, eta_min = 1e-5) |
| Label Smoothing | 0.01 |
| Weight Decay | 1e-4 |
| Early Stopping Patience | 25 epochs |

</details>

#### Test Metrics

| Metric | Value |
|--------|-------|
| Accuracy | **62.60%** |
| Macro F1 | **0.630** |
| Loss | 1.42 |

A single frame with no person or temporal structure sets the floor for the ladder.

<details>
<summary><b>Evaluation plots</b></summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline1/Confusion%20Matrix.png) | ![Classification Report](plots/baseline1/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline1/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline1/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 3 — Person Crops → Frozen Backbone → Concat-Pool → MLP

**First use of person crops — but no time.** A two-stage architecture. **Stage A** trains a **ResNet-50** end-to-end on individual **player crops** to classify the 9 person actions (`blocking`, `digging`, …, `waiting`). **Stage B** **freezes that backbone** (`fc = Identity`), pushes a clip's per-player crops through it to a `(P, 2048)` feature matrix, applies **concat max+mean pooling** across players → `(2 × 2048)`, and trains a small **MLP head** for the 8 group activities.

The concat pool gives the head two complementary signals: max captures *"is any player exhibiting feature k strongly?"* and mean captures *"what's the typical team level of feature k?"*. Class-weighted CrossEntropy is used in both stages to counter the heavy `standing` skew in Stage A (~70% of all crops) and the rare `l/r_winpoint` classes (~2.5× rarer than `spike/pass/set`) in Stage B.

**Network and tensor shapes**

| Stage A: person actions (9 classes) | Stage B: group activity (8 classes) |
|:---:|:---:|
| <img src="plots/architecture/baseline3_stage_a_shapes.png" width="380" alt="Baseline 3 Stage A network with tensor shapes"> | <img src="plots/architecture/baseline3_stage_b_shapes.png" width="420" alt="Baseline 3 Stage B network with tensor shapes"> |

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 3 architecture](plots/architecture/baseline3.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline3.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Backbone | ResNet-50 (pretrained) — `cfg.model.name` switchable to `resnet101` |
| Stage A (person-action) | up to 50 epochs, lr = 1e-3, full backbone, class-weighted CE |
| Stage B (group-activity head) | up to 50 epochs, lr = 1e-3, frozen backbone, MLP head |
| Stage B pool | `concat` (max + mean), classifier in = 2 × 2048 |
| MLP head | `Linear(4096, 512) → ReLU → Dropout(0.4) → Linear(512, 8)` |
| Optimizer | SGD, momentum 0.9, Nesterov, weight decay 5e-4 |
| LR Scheduler (Stage B) | CosineAnnealingLR |
| Label Smoothing | 0.01 |
| Batch Size | 16 clips (~12 player crops each) |
| Transforms | `crop_transforms.yaml` — direct 224×224 warp, whole player visible |
| Class-weighted loss | inverse-frequency (`w_k = N / (K · n_k)`), both stages |
| Multi-GPU | `nn.DataParallel` when `n_gpus > 1` (Kaggle dual-T4 ready) |
| Early Stopping Patience | 10 epochs per stage |

</details>

#### Test Metrics

| Metric | Value |
|--------|-------|
| Accuracy | **60.73%** |
| Macro F1 | **0.589** |
| Loss | 1.09 |

Stage A reaches 70.4% best validation accuracy (macro F1 0.512) on the 9 person actions; Stage B reaches 60.0% (0.584) on the 8 group activities.

**Known limitation:** the model overfits — final train accuracy is ~95% in both stages against ~58–70% validation. To be addressed with stronger augmentation / dropout / earlier stopping.

<details>
<summary><b>Evaluation plots</b></summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline3/Confusion%20Matrix.png) | ![Classification Report](plots/baseline3/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline3/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline3/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 4 — Temporal Image Classifier (Frozen B1 Backbone → LSTM)

**First use of time — but no persons.** Each clip's **9-frame window** goes through a **frozen** feature extractor (Baseline 1's fine-tuned backbone), giving a `(9, 2048)` sequence. A single-layer **LSTM** consumes it and its final hidden state is classified into the 8 group activities by an MLP head. Only the **LSTM + head train** (~5.4M params) — the backbone is frozen.

**Network and tensor shapes**

<p align="center"><img src="plots/architecture/baseline4_shapes.png" width="320" alt="Baseline 4 network with the tensor shape at each step"></p>

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 4 architecture](plots/architecture/baseline4.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline4.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Feature extractor | ResNet-50, frozen, loaded from `baseline1_run2.pt` |
| Input | 9 full frames per clip, 224×224 warp (`default_transforms.yaml`) |
| LSTM | hidden 512, 1 layer |
| MLP head | `Linear(512, 256) → ReLU → Dropout(0.3) → Linear(256, 8)` |
| Optimizer | SGD lr = 1e-3, momentum 0.9, Nesterov, weight decay 5e-4 |
| LR Scheduler | CosineAnnealingLR |
| Batch Size | 16 clips (144 frames/step through the frozen backbone) |
| Class-weighted loss | inverse-frequency, label smoothing 0.01 |
| Early Stopping | patience 10 (stopped at epoch 14; best epoch 4) |

</details>

#### Test Metrics

| Metric | Value |
|--------|-------|
| Accuracy | **66.12%** |
| Macro F1 | **0.673** |
| Loss | 1.05 |

Adding temporal context over B1's own features is worth **+3.5 accuracy points / +0.043 macro-F1** versus B1's single-frame result — the first direct evidence in this project that motion carries group-activity signal.

**Known limitation:** convergence is extremely fast (best validation F1 at epoch 4, train accuracy ~99% by epoch 14) — the same overfitting pattern as B1/B3, and the strongest argument yet for a shared regularization pass.

<details>
<summary><b>Evaluation plots</b></summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline4/Confusion%20Matrix.png) | ![Classification Report](plots/baseline4/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline4/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline4/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 5 — Temporal Person-Level Model (Per-Player LSTM → Pool → MLP)

**Persons AND time, at the player level.** A two-stage temporal extension of B3. **Stage A** feeds each player's 9-crop sequence through B3's **frozen** backbone and trains a **per-player LSTM** + head on the 9 person actions. **Stage B** freezes the Stage-A model, takes **one LSTM summary per player**, **pools across players** (masked concat, max ‖ mean), and trains an MLP for the 8 group activities. The pooling is **side-blind** — the root of the left/right winpoint confusion that surfaces here and persists through B7. Padded players are excluded from loss and pooling via the collate mask.

**Network and tensor shapes**

| Stage A: person actions (9 classes) | Stage B: group activity (8 classes) |
|:---:|:---:|
| <img src="plots/architecture/baseline5_stage_a_shapes.png" width="380" alt="Baseline 5 Stage A network with tensor shapes"> | <img src="plots/architecture/baseline5_stage_b_shapes.png" width="420" alt="Baseline 5 Stage B network with tensor shapes"> |

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 5 architecture](plots/architecture/baseline5.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline5.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Feature extractor | ResNet-50, frozen, loaded from `baseline3_stage_a_run2.pt` |
| Input | 9-frame crop window per player (`crop_transforms.yaml`, 224×224 warp) |
| Shared player LSTM | hidden 3072, 1 layer |
| Stage B pool | `concat` (max ‖ mean) → classifier in = 2 × 3072 |
| MLP head | `Linear(6144, 3072) → LayerNorm → ReLU → Dropout(0.2) → Linear(3072, 1536) → LayerNorm → ReLU → Dropout(0.2) → Linear(1536, 8)` |
| Optimizer | SGD lr = 1e-3, momentum 0.9, Nesterov, weight decay 5e-4 |
| LR Scheduler (Stage B) | CosineAnnealingLR |
| Batch | effective 8 = micro 4 × 2 gradient-accumulation steps |
| Class-weighted loss | inverse-frequency, both stages; label smoothing 0.01 |
| Early Stopping | patience 10 (Stage A: 25 epochs, best 15; Stage B: 34 epochs) |

</details>

#### Test Metrics (run 4)

| Metric | Value |
|--------|-------|
| Accuracy | **66.34%** |
| Macro F1 | **0.619** |
| Loss | 0.97 |

**Analysis.** B5 posts the best test accuracy of baselines B1–B5 (66.3% vs B4's 66.1%, B1's 62.6%, B3's 60.7%) and the best test loss of the project (0.97), and it dominates on the core activities: spike F1 reaches **0.78–0.80** and set **0.71** on both sides — per-player temporal modeling clearly pays off over B3's single-frame crops and B4's scene-level features. Cross-activity confusion is nearly eliminated (a spike is almost never called a pass or set).

The macro-F1 (0.619) nevertheless trails B4 (0.673), and the cause is a single failure mode: **`l_winpoint` / `r_winpoint` confusion — the worst left/right confusion of any baseline in this project**. `r_winpoint` collapses to 0.08 recall / 0.13 F1, with **83% of true `r_winpoint` clips predicted as `l_winpoint`** (and a further 13% of `l_winpoint` leaking the other way). The explanation is structural: max/mean pooling across all ~12 players is orderless and position-blind, so the pooled vector carries no signal about *which side of the net* the players are on. Pass/spike/set survive because the acting players' poses differ, but winpoint clips show both teams in near-identical celebration/standing poses — side identity is the *only* discriminative signal, and the pooling erases it. This is precisely the failure B8's team-split pooling (pool each team's 6 players separately, concatenate) is designed to fix.

<details>
<summary><b>Evaluation plots</b></summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline5/Confusion%20Matrix.png) | ![Classification Report](plots/baseline5/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline5/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline5/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 6 — Scene-Level Temporal Model (Pool per Frame → LSTM → Skip Conv1d Fusion)

**Time at the scene level, plus the first skip connection.** B6 moves the temporal model from the player level (B5) to the **scene level**: each frame's crops go through B3's **frozen** backbone and are **max-pooled across players per frame** → a `(9, 2048)` scene sequence. A **scene-level LSTM** consumes it, and — instead of only the last hidden state — all 9 hidden states are concatenated **along time with a projection of the pooled features (skip connection)** → `(18, 512)`, which a **global-kernel Conv1d** collapses into a 128-dim clip summary.

**Stage A** pretrains the LSTM + projection + Conv1d on the 9 person actions using single-player tracks (P=1, so the per-frame pooling is an identity). **Stage B** is two-phase, mirroring B1: a **linear probe** (temporal model frozen, MLP head only), then a **joint fine-tune** that unfreezes the LSTM/projection/Conv1d with differential learning rates. The ResNet extractor stays frozen throughout.

**Network and tensor shapes**

| Stage A: person actions (9 classes) | Stage B: group activity (8 classes) |
|:---:|:---:|
| <img src="plots/architecture/baseline6_stage_a_shapes.png" width="380" alt="Baseline 6 Stage A network with tensor shapes"> | <img src="plots/architecture/baseline6_stage_b_shapes.png" width="420" alt="Baseline 6 Stage B network with tensor shapes"> |

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 6 architecture](plots/architecture/baseline6.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline6.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Feature extractor | ResNet-50, frozen, loaded from `baseline3_stage_a_run2.pt` |
| Input | 9-frame crop window per player (`crop_transforms.yaml`, 224×224 warp) |
| Player pool (per frame, pre-LSTM) | masked **max** over players → `(9, 2048)` scene sequence |
| Scene LSTM | hidden 512, 1 layer |
| Skip connection | pooled features → `Linear(2048, 512)`, concat with LSTM outputs along time → `(18, 512)` |
| Temporal fusion | `Conv1d(512→256, k=18) → BN → ReLU → Conv1d(256→128, k=1) → BN` → 128-dim summary |
| MLP head | `Linear(128, 512) → LayerNorm → ReLU → Dropout(0.2) → Linear(512, 256) → LayerNorm → ReLU → Dropout(0.2) → Linear(256, 8)` |
| Stage A | 9-action pretrain on P=1 tracks; SGD lr = 1e-3; 28 epochs (early stop, best at 13; val action F1 0.539) |
| Stage B phase 1 | linear probe, head only, lr = 1e-3 flat, 10 epochs |
| Stage B phase 2 | joint fine-tune: temporal lr = 1e-4, head lr = 1e-3 (×10), CosineAnnealingLR, 50 epochs |
| Batch | effective 8 = micro 4 × 2 gradient-accumulation steps |
| Class-weighted loss | inverse-frequency, both stages; label smoothing 0.01 |

</details>

#### Test Metrics (run 2)

| Metric | Value |
|--------|-------|
| Accuracy | **70.53%** |
| Macro F1 | **0.686** |
| Loss | 1.04 |

**Analysis.** B6 is the **first baseline to lead on both metrics**: accuracy jumps **+4.2 points over B5** (70.5% vs 66.3%) and macro-F1 edges past B4's long-standing best (0.686 vs 0.673). Scene-level temporal modeling over pooled person features — the paper's "two-stage model without LSTM 1", which scores 74.7% there — clearly beats both scene-level features without persons (B4) and per-player summaries without scene dynamics (B5), and the remaining ~4-point gap to the paper's number is consistent with our frozen (rather than end-to-end) backbone.

The two-phase Stage B was decisive, and the phase curves prove why: the **linear probe plateaued at 0.426 val F1** — a frozen LSTM pretrained only on person actions is a poor group-activity descriptor (the same lesson as the discarded run 1, which froze everything and stalled at 0.33) — while **joint fine-tuning lifted val F1 to 0.646 (+0.22)**. The scene LSTM has to see the group labels; the probe merely gives the head a stable starting point before the temporal weights move.

Per-class, B6 is strong on the acting-player activities — spike F1 hits **0.86/0.82** (l/r) and set 0.72/0.69 — and it **halves B5's winpoint collapse without any team-aware pooling**: `r_winpoint` recall recovers from 0.08 to **0.47** (F1 0.13 → 0.49) and `l_winpoint` reaches F1 0.55. Scene-level temporal context evidently carries some side signal that per-player last-hidden summaries lost. Still, **left/right confusion is now the dominant remaining error across the board**: 47% of true `r_winpoint` goes to `l_winpoint`, l/r-pass leak 20–22% into each other, and 21% of `l_set` is called `r_set` — the model is often right about *what* happened but guesses *which side*. All-player max pooling remains side-blind; that is exactly B8's team-split target. Overfitting is the other standing issue (Stage A train F1 0.96 vs val 0.54; fine-tune train 0.93 vs val 0.64).

<details>
<summary><b>Evaluation plots</b></summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline6/Confusion%20Matrix.png) | ![Classification Report](plots/baseline6/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline6/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline6/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 7 — Full Hierarchical Model (Player LSTM₁ → Pool per Frame → Scene LSTM₂, with skips)

**The full hierarchy — two LSTMs and two skips; the strongest model without team structure (only B8 beats it).** B7 is the paper's two-stage hierarchical model: a **player-level LSTM₁** runs over each player's 9-frame track, players are pooled per frame into a scene sequence, and a **scene-level LSTM₂** models the clip. On top of the paper it keeps **two skip connections**: (1) **player-level, feature-axis** — each timestep's per-player vector is `[LSTM₁ output ‖ projected backbone features]` (the paper's fc7‖hidden trick), so appearance rides alongside the temporal summary while the time axis survives for LSTM₂; (2) **scene-level, time-axis** — B6's recipe of concatenating LSTM₂'s hidden states with a projection of the pooled scene features along time, then a **global-kernel Conv1d** fusion.

**Stage A** pretrains LSTM₁ + projection on the 9 person actions (P=1 tracks). **Stage B** is two-phase (mirroring B6): a probe with the player model frozen, then a joint fine-tune that unfreezes LSTM₁ + projection at a lower LR. Both stages select the best checkpoint on validation **accuracy**.

**Network and tensor shapes**

| Stage A: person actions (9 classes) | Stage B: group activity (8 classes) |
|:---:|:---:|
| <img src="plots/architecture/baseline7_stage_a_shapes.png" width="380" alt="Baseline 7 Stage A network with tensor shapes"> | <img src="plots/architecture/baseline7_stage_b_shapes.png" width="420" alt="Baseline 7 Stage B network with tensor shapes"> |

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 7 architecture](plots/architecture/baseline7.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline7.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Feature extractor | ResNet-50, frozen, loaded from `baseline3_stage_a_run2.pt` |
| Player LSTM₁ | hidden 512, 1 layer; per-player repr = LSTM ‖ proj = **1024** |
| Scene LSTM₂ | hidden 512; input = pooled scene seq (2048 for concat pool) |
| Scene fusion | `Conv1d(512→256, k=18) → BN → ReLU → Conv1d(256→128, k=1) → BN` → 128-dim summary |
| MLP head | `Linear(128, 512) → LN → ReLU → Drop(0.2) → Linear(512, 256) → LN → ReLU → Drop(0.2) → Linear(256, 8)` |
| Optimizer (run 3) | Stage A: **AdamW**, lr 1e-3. Stage B: probe lr 1e-2, then fine-tune with **SGD** (momentum 0.9, Nesterov), player 1e-3 / scene 1e-2. The current config uses AdamW. |
| Stage B | 10-epoch probe → 50-epoch joint fine-tune, CosineAnnealingLR |
| Batch | effective 8 = micro 4 × 2 gradient-accumulation steps |

</details>

#### Test Metrics (run 3)

| Metric | Value |
|--------|-------|
| Accuracy | **73.75%** |
| Macro F1 | **0.701** |
| Loss | **0.89** |

**Analysis.** B7 is the **best model without team-split pooling** (only B8 beats it) — accuracy **+3.2 points over B6** (73.8% vs 70.5%), macro-F1 **+0.015** (0.701 vs 0.686), and a lower test loss (0.89). The full hierarchy pays off: a player-level LSTM that adapts, feeding a scene-level LSTM, beats B6's single scene-level LSTM over pooled frames.

The result hinges entirely on the **two-phase Stage B**, and the phase curves show why. With the player LSTM₁ frozen, the probe plateaus at ~0.51 validation accuracy; unfreezing LSTM₁ for the joint fine-tune lifts validation accuracy to ~0.68 (**+0.17**). That's the same lesson as B6 — the pretrained temporal weights must be allowed to adapt to the group task — and it's why B7's earlier *frozen* single-phase run scored only 65.8%, below B6. Unfreezing turned that into +7.9 points, and B7 held the top spot until team-split pooling (B8) surpassed it.

What B7 still does **not** fix is the left/right confusion: it pools all players side-blind, so winpoint/pass/set still leak across sides (see the confusion matrix). That is exactly what B8's team-split pooling targets.

<details>
<summary><b>Evaluation plots</b> (run 3)</summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline7/Confusion%20Matrix.png) | ![Classification Report](plots/baseline7/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline7/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline7/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 8 — Team-Split Pooling (B7 + group-style pooling)

**B7 + team structure — the one thing every prior model ignores.** B8 is B7 with **one architectural change**: instead of pooling all ~12 players into a single scene vector (side-blind), **each team's players are pooled separately and the two team vectors concatenated**. This preserves *which side did what* — the signal every earlier baseline erases, and the direct fix for the dominant **left/right confusion** (winpoint, pass, set). **Both of B7's skip connections are kept unchanged**; only the scene vector doubles in width (LSTM₂ input → 4·H1 for max/mean, 8·H1 for concat).

Team membership comes from the data loader in **team mode** (`with_teams=True`): the collate emits a per-player `team_ids` tensor (0 = left court side, 1 = right, −1 for padding), derived once per clip from box center-x ordering — the paper's method, applied as a fixed per-track label so it coexists with the track-consistency the LSTMs require. Uneven or zero-player teams are handled by masking (a missing team pools to a zero vector, no NaN).

**Network and tensor shapes**

| Stage A: person actions (9 classes) | Stage B: group activity (8 classes) |
|:---:|:---:|
| <img src="plots/architecture/baseline8_stage_a_shapes.png" width="380" alt="Baseline 8 Stage A network with tensor shapes"> | <img src="plots/architecture/baseline8_stage_b_shapes.png" width="420" alt="Baseline 8 Stage B network with tensor shapes"> |

<details>
<summary><b>Architecture</b> (D2 diagram — click to enlarge)</summary>

![Baseline 8 architecture](plots/architecture/baseline8.png)

</details>

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline8.yaml</code>)</summary>

The architecture is identical to B7, except the per-frame pooling is **per-team** and the scene vector doubles:

| Hyperparameter | Value |
|---|---|
| Everything else | as B7's current config (`configs/baseline8.yaml`), with AdamW in both stages and the `baseline3_stage_a_run3` backbone |
| Loader | `with_teams=True` → emits `team_ids` per player |
| Per-team pool | max / mean / **concat** → team_width = 2·H1 or 4·H1 |
| Scene vector | concat of the two teams → LSTM₂ input = 4·H1 (max/mean) or **8·H1** (concat) |

</details>

#### Test Metrics (run 1)

| Metric | Value |
|--------|-------|
| Accuracy | **85.64%** |
| Macro F1 | **0.855** |
| Loss | **0.51** |

**Analysis.** B8 is by far the **best of B1–B9** — **+11.9 accuracy / +0.154 macro-F1 over B7** (85.6% vs 73.8%), and it clears the CVPR-2016 paper's full model (81.9%). The single change from B7 — pooling each team separately instead of all players together — is responsible, and its effect is visible exactly where predicted.

The confusion matrix shows the **left/right confusion is fixed**. `r_winpoint`, which collapsed to ~0.08 recall in B5 and ~0.38 in B7 (47% of it predicted as `l_winpoint`), now sits at **0.86** with only 5% cross-side leak; `l_winpoint` reaches **0.83**. The l/r-pass swap (20–24% each way in B6/B7) is gone — both at **0.86–0.87**. Spike is near-perfect (**0.93 / 0.90**). What remains is *within-side* confusion (e.g. `l_set` → `l_spike` 12%), not left/right — the model now reliably knows which team acted.

The two-phase Stage B again mattered, but note how strong team pooling is on its own: the **probe alone** (player LSTM₁ frozen) reached **0.826 val accuracy** — already above B7's fully-fine-tuned 0.68 — and the joint fine-tune lifted it to 0.84.

> [!note]
> **Ablation caveat:** B8 used the `baseline3_stage_a_run3` backbone while B7 used `run2` (a slightly weaker one, person-action val acc 70.4% vs 75.0%), and B8's Stage B used AdamW while B7's fine-tune used SGD. So the +11.9 gain conflates team-split pooling with a better backbone and a different optimizer. The pooling is clearly dominant — the paper's own team-pooling ablation is +11.6, and the probe alone already beats B7 — but a perfectly clean comparison would re-run B7 on `run3` with B8's optimizer settings.

<details>
<summary><b>Evaluation plots</b> (run 1)</summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline8/Confusion%20Matrix.png) | ![Classification Report](plots/baseline8/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline8/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline8/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 9 — One Model, No Player Annotations

**The control experiment.** Every baseline from B3 onward is built on the paper's premise: group activity is a function of *what the individual players are doing*, so you need boxes, per-player tracks, person-action labels, and a hierarchy to pool them. B9 tests that premise by discarding all of it. One **YOLO26-x classifier** sees the whole 224×224 frame and predicts one of the 8 group activities directly. No detector head, no crops, no `team_ids`, no LSTM, no Stage A — and **not a single player annotation is read**. It is the "just throw a big pretrained model at it" answer, included precisely because it is the honest thing to compare the hierarchy against.

Two pieces of plumbing make it fit the project. `utils/yolo_export.py` rewrites the same annotations into the ImageFolder layout Ultralytics needs (`<root>/<split>/<class>/*.jpg`), honouring the project's video split so the test set is the same 16 videos — and **warps frames to a square** rather than symlinking them, because Ultralytics' `Resize(shortest edge) + CenterCrop` would throw away 44% of the court width, and with 8 classes that come in left/right pairs the court width *is* the label. `utils/yolo_probe.py` walks the scale ladder (x → l → m → s → n) to find the largest architecture the GPU can train, then ladders the batch size for it, and writes a report `models/baseline9.py` reads automatically.

**Network and tensor shapes**

<p align="center"><img src="plots/architecture/baseline9_shapes.png" width="320" alt="Baseline 9 network with the tensor shape at each step"></p>

<details>
<summary><b>Hyperparameters</b> (constants at the top of <code>models/baseline9.py</code> — B9 has no Hydra config)</summary>

| Hyperparameter | Value | Why |
|---|---|---|
| Model | `yolo26x-cls.pt` (pretrained) | Largest scale `utils.yolo_probe` fit on the card |
| Batch / imgsz | 64 / 224 | Probed; 224 matches the exporter's square warp so the center crop is a no-op |
| Epochs / patience | 100 / 25 | Ultralytics' own early stopping |
| Optimizer | `auto` (Ultralytics) → AdamW, lr0 0.01, wd 5e-4 | Left at the framework default |
| `fliplr` / `flipud` | **0.0** / 0.0 | A mirrored frame is a *different class* (`l_set` ↔ `r_set`) — the 0.5 default would relabel half the training set |
| `scale` | 0.2 | RandomResizedCrop keeps 80–100%; the 0.5 default can crop away the acting side of the court |
| `erasing` / erase scale | 0.2 / **(0.005, 0.02)** | Ultralytics exposes only the *probability*; torchvision's default box is up to **33% of the frame**, which erased the acting player outright. Capped at one player box (~2% of a 224² frame) by `make_erasing_shrinker()` |
| Logging | `Trainer.log_epoch` / `record_test` | Ultralytics owns the loop, but the scalars, JSON history and hparams card come out in B1–B8's format |

</details>

#### Test Metrics (run 3 — the checkpoint on disk)

| Metric | Value |
|--------|-------|
| Accuracy | **78.86%** |
| Macro F1 | **0.802** |
| Top-5 accuracy | 98.86% |
| Test loss | — (Ultralytics' standalone `val()` reports accuracy only) |

**Analysis — B9 fails in the opposite direction from B1–B7.** The whole B5→B8 storyline was *left/right confusion*: side-blind pooling made `r_winpoint` collapse to 0.08 recall in B5 and 0.38 in B7, and team-split pooling in B8 was the fix. B9 does not have that problem at all. Its **winpoints are its two best classes** (`l_winpoint` **0.90**, `r_winpoint` **0.86**, with only 6–8% cross-side leak), which makes sense: a winpoint is a whole-scene state — players scattered and celebrating — and a full-frame model reads scene layout naturally, without needing to know who did what.

What B9 gets wrong is the **fine-grained action distinction *within* a side**. The five biggest off-diagonal cells are all same-side action swaps: `r_set` → `r-pass` **0.23**, `l_set` → `l-pass` **0.17**, `r-pass` → `r_set` **0.16**, `r_spike` → `r_set` **0.11**, `l-pass` → `l_set` **0.11**. Set and pass differ by one player's arm posture — overhead fingertips vs. forearm platform — and in a 224×224 full frame that player is roughly **17×62 pixels**. The information is simply not resolvable at that scale. Spike, which has a distinctive whole-body silhouette (a jump at the net), survives fine (**0.87 / 0.82**).

That is exactly the trade the hierarchy makes explicit: **player crops buy resolution on the action; team-split pooling buys the side.** B9 gets the side for free from global scene layout and loses the action; B1–B7 got the action from crops and lost the side until B8 fixed it.

> [!warning]
> **B9 overfits hard.** By epoch 98 training loss is **0.0027** while validation loss has climbed to **1.93** from a minimum near 1.21 — the model memorized 21.5k frames long before it stopped improving. This is why the erasing augmentation matters here, and it is also the most likely reason run 1 (which ran Ultralytics' *default* erasing — 40% of frames, up to a third of the frame blanked) scored **83.17% / 0.846**, its best result, while later runs with the erasing dialled down landed at 78.9–79.7%. The heavy occlusion was acting as the regularizer. Run 1's weights were overwritten (`exist_ok=True` reuses the run directory), so its plots cannot be regenerated — the metrics above are run 3's, which is the checkpoint that still exists.

<details>
<summary><b>Evaluation plots</b> (run 3)</summary>

| Confusion Matrix | Classification Report |
|:---:|:---:|
| ![Confusion Matrix](plots/baseline9/Confusion%20Matrix.png) | ![Classification Report](plots/baseline9/Classification%20Report.png) |
| **Precision-Recall Curves** | **mAP & F1 per Class** |
| ![Precision-Recall Curves](plots/baseline9/Precision-Recall%20Curves.png) | ![mAP & F1](plots/baseline9/mAP%20%26%20F1%20Score%20per%20Class.png) |

</details>

### Baseline 10 — Attention on Top of B8

**What does attention add to the trained B8?** In B8 the players never see each other: each has its own LSTM₁ track, and pooling merges them. Each B10 variant changes **one part** of B8 into attention and keeps the rest:

- **B10 A, player attention:** in every frame, the players attend to each other before the team pooling. A learned embedding marks each player's team. The block is residual and starts as an identity, so training starts exactly at B8.
- **B10 B, temporal attention:** a Transformer layer over the 9 frames, read out by a CLS token, replaces LSTM₂, its skip and the Conv1d.
- **B10 C, attention pooling:** two learned queries per team replace max ‖ mean.

**Network and tensor shapes** (yellow: loaded from the trained B8, then fine-tuned · green: new)

| B10 A: player attention | B10 B: temporal attention | B10 C: attention pooling |
|:---:|:---:|:---:|
| <img src="plots/architecture/baseline10a_shapes.png" width="280" alt="Baseline 10 A network with tensor shapes"> | <img src="plots/architecture/baseline10b_shapes.png" width="280" alt="Baseline 10 B network with tensor shapes"> | <img src="plots/architecture/baseline10c_shapes.png" width="280" alt="Baseline 10 C network with tensor shapes"> |

<details>
<summary><b>Hyperparameters</b> (<code>configs/baseline10.yaml</code>, <code>baseline10{a,b,c}.yaml</code>)</summary>

| Hyperparameter | Value |
|---|---|
| Starting point | the complete trained B8 (`baseline8_stage_b_run1.pt`); only the attention is new |
| Phase 1: warm-up | 10 epochs, B8 frozen, attention lr 1e-3 |
| Phase 2: fine-tune | up to 50 epochs from the best warm-up epoch; B8 lr 1e-5, attention lr 1e-4, both cosine → 1e-6 |
| Early stopping | patience 15, on validation accuracy |
| Always frozen | ResNet-50, Stage A's action head, BatchNorm statistics |
| Optimizer / batch | AdamW, weight decay 5e-4 / 8 (micro-batches of 4) |
| Input | cached backbone features; 4 colour-jittered copies per training clip |
| Attention size | A: 256 wide, 4 heads · B: 512 wide, 8 heads · C: 2 queries |

</details>

#### Test Metrics

| Model | Accuracy | Macro F1 | Loss |
|---|---:|---:|---:|
| B8 on the same features | 86.01% | 0.860 | 0.52 |
| **B10 A** (run 4, best of 5 seeds) | **88.33%** | **0.883** | **0.49** |
| B10 B (run 2, one seed) | 84.14% | 0.841 | 0.62 |
| B10 C (run 2, one seed) | 86.84% | 0.865 | 0.56 |

**Analysis.** **Letting the players attend to each other gives the best model in the project.** B10 A's best run is **+2.3 points** over B8 on the same features, and all five seeds beat B8 (every run is in `logs/baseline10a/`). C's gain is 11 clips out of 1,337, which is within noise. B is probably worse than B8: it throws away the trained LSTM₂ and Conv1d and has to learn the scene model again from 2,152 clips.

The **starting point mattered**. A first attempt (run 1 of each variant) reused only B8's player LSTM₁ and trained the scene modules from scratch next to the attention; all three ended below B8 (83.8%, 79.7% and 83.8%). Starting from the complete B8, warming up the attention alone and then fine-tuning B8 very slowly fixed that.

> [!note]
> **What this does not show.** B8 was not given the same extra fine-tuning *without* attention, so part of the gain may come from the fine-tuning itself. All runs start from one B8 checkpoint. And B10 still overfits: training accuracy reaches about 98–99%.

---

### B1–B8 vs. B9 — What the Hierarchy Buys

| | B8 (full hierarchy) | B9 (one model) |
|---|---|---|
| Test accuracy | **85.64%** (clip-level) | 78.86% frame-level (best run 83.17%) |
| Macro F1 | **0.855** | 0.802 |
| Annotations used | boxes + tracks + 9 person actions + team sides | **scene label only** |
| Pipeline | detect → track → crop → backbone → LSTM₁ → team pool → LSTM₂ → head | resize → classifier |
| Training stages | 3 (Stage A, Stage B probe, Stage B fine-tune) + a pretrained B3 backbone | 1 |
| Best classes | winpoint 0.83/0.86, spike 0.93/0.90 | winpoint **0.90/0.86**, spike 0.87/0.82 |
| Worst failure | *(fixed in B8)* left/right side confusion | set ↔ pass **within** a side (0.17–0.23) |
| Code | ~500 lines + shared loader/trainer | ~330 lines, one `model.train()` call |

**The honest reading** (B10 A, which came later, widens the gap further). B8 wins — by 6.8 points on its best-run comparison, ~2.5 points if you compare B9's best run — and it wins on the metric that matters, macro F1 (0.855 vs 0.846 at best). But it needs the *entire* annotation stack to do it: every player box, every track, 9 person-action labels, and a court-side assignment, plus a three-stage training schedule and a pretrained person backbone. B9 needs a directory of JPEGs sorted into 8 folders.

So the hierarchy is worth roughly **+3 to +7 accuracy points** — real, reproducible, and consistent with the paper's own ablations — but it is not the difference between working and not working, and a project that has only scene labels is not stuck. The more useful conclusion is *where* the gap lives: B9's error budget is dominated by set↔pass confusion that a full-frame model at 224² physically cannot resolve, which says the player crops are earning their keep on **action resolution**, not on scene understanding. A B9 variant at higher `imgsz`, would close part of the gap — and both are cheaper than the annotation pipeline. A clip-level majority vote over its 10 frames per clip (now implemented as `--clip-level`) was the free fix, and it turned out to be small: **78.86% → 80.33%**, so against B8's 85.64% the like-for-like gap is **~5.3 points**, not the ~7 the per-frame number suggested.

---

## Inference & API

B8 can be served locally. It needs **tracked player boxes**, so the service runs on clips from the dataset's validation split (boxes included) instead of arbitrary uploaded video.

```bash
uv run uvicorn src.api.main:app --port 8000     # UI at http://localhost:8000/ , API docs at /docs
curl "localhost:8000/predict/random-validation?seed=3"                       # JSON: prediction, 8 probabilities, per-frame player boxes
curl "localhost:8000/predict/random-validation/video?seed=3" -o clip.gif     # boxes coloured by team + predicted vs. true label
curl -X POST localhost:8000/predict/clip -H 'content-type: application/json' \
     -d '{"video_id": "24", "clip_id": "12585"}'                             # a specific validation clip
```

| Piece | File |
|-------|------|
| Load B8 from a checkpoint (architecture read from tensor shapes, no Hydra) | `src/inference/b8.py` |
| Pick / load a validation clip, with raw frames and boxes | `src/inference/sample.py` |
| Draw boxes + prediction, write GIF/MP4 | `src/inference/render.py` |
| FastAPI app | `src/api/main.py` |
| Browser UI (random or chosen clip, annotated GIF, probability bars) | `src/api/static/index.html`, served at `/` |
| Preprocessing sanity check | `uv run python -m src.inference.check --n 200` |

The checkpoint is `saved_models/baseline8_stage_b_run1.pt` (override with `VB_B8_CKPT`). `src.inference.check` scores random validation clips as a wiring check — it measured **82.0% on 200 clips**, consistent with the reported test numbers but **not** a replacement for them; the results tables above remain the test split. `uv run pytest tests` runs the API, UI and aggregation tests (12).

### Hugging Face

| What | Where |
|------|-------|
| Weights + model card (B8) | [`OmarTBakr/volleyball-activity-b8`](https://huggingface.co/OmarTBakr/volleyball-activity-b8) |
| Demo Space (static) | [`OmarTBakr/volleyball-activity-demo`](https://huggingface.co/spaces/OmarTBakr/volleyball-activity-demo) |

Both repos are **public**. The Space is **static**: it shows B8's *precomputed* predictions on 20 held-out validation clips (2 per activity plus 4 random, fixed seed, not chosen by outcome) rather than running the model, because Gradio Spaces on free CPU need a Hugging Face PRO subscription. Twenty clips illustrate the model; they are not an accuracy estimate (the test split is the reference: 85.64%).

- `space_static/` — the published page; regenerate with `uv run python space/build_static.py`.
- `space/` — a live Gradio version (`app.py`, standalone `b8_model.py`, the 20-clip bundle from `space.build_bundle`). Its probabilities match the repo pipeline exactly on all 20 clips; deploy it as a Gradio Space if you have PRO, or run `python space/app.py` after `pip install gradio`.
- The Hugging Face token lives in `.env` (`HF_TOKEN`, see `.env.example`); `.env` is gitignored.

### Demo

The recording at the [top of this README](#volleyball-group-activity-recognition) has two parts:

- **Local FastAPI UI:** two random validation clips, then a chosen one (video 2, clip 54400), each showing the annotated clip, the predicted vs. true activity, and all 8 probabilities.
- **Hugging Face Space:** clicking through the precomputed clips, then the model card.

The full-length silent video is [`reports/demo/demo_video.mp4`](reports/demo/demo_video.mp4) (48 s, 30 fps); the two parts are also kept separately as `fastapi_ui_demo.gif` and `huggingface_space_demo.gif`. The recordings were captured at about 1.5 frames per second, so the video blends between frames instead of showing true motion.

### TensorBoard demo

[![TensorBoard demo: Stage A and Stage B curves, B7 vs. B8, then the hparams table](reports/demo/tensorboard_demo.gif)](reports/demo/tensorboard_demo.mp4)

The dashboards overlay the runs of every baseline (see [TensorBoard](#tensorboard) to launch them). The walkthrough shows:

1. **Stage A** (person-action pretraining, 9 classes): train/val F1 and loss for all runs.
2. **Stage B** (group-activity classification, 8 classes): the same metrics plus the learning-rate schedule.
3. **B7 vs. B8:** runs filtered to `baseline[78]`, with the Stage B validation F1 expanded. B8's team-split pooling sits around 0.8, while every B7 run levels off near 0.6.
4. **HPARAMS:** one row per run with its hyperparameters and test accuracy, macro-F1 and loss.

Click the animation for the MP4 (35 s, 30 fps, silent; like the main demo, it blends between frames captured at about 1 frame per second).

---

## TensorBoard

Every run logs per-epoch loss, accuracy, and macro-F1 to TensorBoard under `logs/<baseline>/tensorboard/<run>/`, namespaced by stage (`StageA/…`, `StageB/…`). Launch with:

```bash
uv run tensorboard --logdir logs
```

B9 is the exception: `OUT_ROOT` in `models/baseline9.py` redirects its checkpoints **and** its logs to the internal SSD (`~/volleyball_out/`), because the repo's external drive returned I/O errors under the 227 MB-per-improving-epoch checkpoint traffic. Point TensorBoard at both, or set `OUT_ROOT = None` to write beside the repo like every other baseline:

```bash
uv run tensorboard --logdir_spec repo:logs,b9:~/volleyball_out/logs
```

A recorded walkthrough of the dashboards is in [TensorBoard demo](#tensorboard-demo).

---

## Dataset

55 videos, 4,830 clips (41 frames each, labelled on the middle frame). Splits are defined in `configs/data_split.py`:

| Split | Videos | Clips |
|-------|-------:|------:|
| Train | 24 | 2,152 |
| Validation | 15 | 1,341 |
| Test | 16 | 1,337 |

- **8 group activities:** `l-pass`, `r-pass`, `l-spike`, `r_spike`, `l_set`, `r_set`, `l_winpoint`, `r_winpoint` (indices 0–7 in that order).
- **9 person actions:** `blocking`, `digging`, `falling`, `jumping`, `moving`, `setting`, `spiking`, `standing`, `waiting` (indices 0–8).

<details>
<summary><b>Raw directory layout</b></summary>

```
DataSet/
├── volleyball_/videos/{video_id}/
│   ├── annotations.txt                    # group activity + person boxes per clip
│   └── {clip_id}/{frame}.jpg              # 41 frames per clip
├── volleyball-detections/{video_id}/{clip_id}/
│   ├── action_detections.txt              # frame  N  [x y w h score label] × N
│   └── person_detections.txt
├── volleyball_tracking_annotation/{video_id}/{clip_id}/{clip_id}.txt   # id x1 y1 x2 y2 frame … action
├── volleyball_master.json                 # parsed + merged annotations
└── volleyball_master_pickle.pkl           # fast-load cache
```

</details>

---

## Data Pipeline & Loader

**Preprocessing** (`src/data/json_parser.py`, `pickle_dump.py`; see [Quick Start step 2](#2-prepare-the-dataset-one-time)):

1. Merge the detection and tracking files into one master JSON entry per clip (player boxes, track ids, actions).
2. Attach each clip's group-activity label from the video's `annotations.txt`.
3. Cache the metadata as a pickle (~247 MB) and the ~50 GB of frames as a memory-mapped LMDB.

**Loading.** One generic `VolleyballDataset` serves every baseline through constructor flags (shared logic in `src/data/base_dataset.py`). Import it from `src.data.data_loader` (LMDB) or `src.data.kaggle_data_loader` (direct disk reads, for Kaggle); the interface is identical.

```python
from src.data.data_loader import VolleyballDataset, collate_fn

VolleyballDataset(mode="train", n_frames=1, full_image=True)   # B1:    image → group label
VolleyballDataset(mode="train", n_frames=1, crop=True)         # B3:    player crops [P,C,H,W]
VolleyballDataset(mode="train", n_frames=9, full_image=True)   # B4:    9 frames [9,C,H,W]
VolleyballDataset(mode="train", n_frames=9, crop=True)         # B5–B8: 9 frames of crops [9,P,C,H,W]
```

- **`collate_fn`** pads clips to the batch's largest player count and returns a mask: `(crops, person_labels, group_labels, masks)`.
- **`with_teams=True`** (B8) appends `team_ids` `(B, P)`: 0 = left side, 1 = right, -1 = padding, split by box centre-x.
- **Unpackers** (`src/data/unpackers.py`, `get_unpacker(task)`) turn a batch into `(model_inputs, target)` for the shared trainer: `person_frame` (B3 A), `person_seq` (B5 A), `person_track` (B6–B8 A), `group_crop` (B3/B5–B7 B), `group_team` (B8 B). A new baseline needs only a model class and an unpacker.

---

## Project Structure

<details>
<summary><b>Directory tree</b></summary>

```
Project1/
├── configs/
│   ├── __init__.py              # Package exports
│   ├── path_config.py           # All dataset/output paths (local + Kaggle aware)
│   ├── data_split.py            # Train/val/test video IDs
│   ├── labels.py                # Label-to-index mappings (8 group + 9 person)
│   ├── baseline1.yaml           # Hydra config for B1
│   ├── baseline3.yaml           # Hydra config for B3
│   ├── baseline4.yaml           # Hydra config for B4
│   ├── baseline5.yaml           # Hydra config for B5
│   ├── baseline6.yaml           # Hydra config for B6
│   ├── baseline7.yaml           # Hydra config for B7
│   ├── baseline8.yaml           # Hydra config for B8
│   ├── baseline10.yaml          # Shared by B10 A, B and C
│   ├── baseline10{a,b,c}.yaml   # Attention size of each B10 variant
│   └── transforms/
│       ├── default_transforms.yaml  # FULL-FRAME baselines (B1, B4): 224×224 warp
│       └── crop_transforms.yaml     # CROP baselines (B3, B5–B8): 224×224 warp
│
├── src/
│   ├── json_parser.py           # Two-stage parsing pipeline
│   ├── pickle_dump.py           # Singleton pickle dump/load
│   ├── load_frames_into_lmdb.py # Pack frames into LMDB
│   ├── load_frames_into_pickle.py
│   └── data/
│       ├── base_dataset.py      # Shared dataset logic + collate_fn (+ with_teams / team_ids)
│       ├── data_loader.py       # LMDB backend
│       ├── kaggle_data_loader.py# Direct-from-disk backend (Kaggle)
│       ├── unpackers.py         # Central batch unpackers (person/group/team) + factory
│       ├── data_summary.py      # Statistics and class distributions
│       └── visualize_data.py    # Dataset visualization
│
├── models/
│   ├── baseline1.py             # B1: Two-stage fine-tuned ResNet50 (✅ done)
│   ├── baseline3.py             # B3: Person-then-group crop classifier (✅ done)
│   ├── baseline4.py             # B4: Frozen backbone → LSTM temporal classifier (✅ done)
│   ├── baseline5.py             # B5: Per-player LSTM → pooled group head (✅ done)
│   ├── baseline6.py             # B6: Pooled-scene LSTM + skip Conv1d (✅ done)
│   ├── baseline7.py             # B7: hierarchical two-LSTM + skips (✅ done — 73.8%)
│   ├── baseline8.py             # B8: B7 + team-split pooling (✅ done — 85.6%, deployed in the demo)
│   ├── baseline9.py             # B9: single YOLO classifier, no annotations (✅ done — 78.9%)
│   ├── baseline10_common.py     # B10: loads the trained B8, two-phase training
│   ├── baseline10a.py           # B10 A: attention between players (✅ done — best, 88.3%)
│   ├── baseline10b.py           # B10 B: attention over the frames (✅ done — 84.1%)
│   └── baseline10c.py           # B10 C: attention pooling (✅ done — 86.8%)
│
├── utils/
│   ├── utility.py               # Epoch driver + class-weight tools + checkpoint I/O
│   ├── trainer.py               # Shared Trainer: one stage per run_stage(); log_epoch/record_test are the log sink B9 reuses
│   ├── featureExtractor.py      # Frozen CNN feature extractor (ImageNet or B1 checkpoint)
│   ├── evaluate.py              # Post-training evaluation + plots (all baselines, incl. B9's YOLO path)
│   ├── cache_features.py        # B10: cache the frozen backbone's features
│   ├── plotting.py              # Confusion matrix, PR curves, mAP
│   ├── yolo_export.py           # B9: frames → Ultralytics ImageFolder tree (square-warped)
│   ├── yolo_probe.py            # B9: largest model scale + batch this GPU can train
│   ├── download_models.py       # Pull trained checkpoints from Google Drive
│   └── load_model_config.py     # Hydra config → transforms/scheduler builders
│
├── reports/
│   ├── report.tex               # LaTeX report
│   ├── figures/                 # Report figures (incl. demo thumbnail)
│   └── demo/                    # FastAPI UI + HF Space recordings (GIFs, MP4)
│
├── software_engineering/        # PlantUML user stories, use case, sequence and class diagrams
│
├── DataSet/                     # Raw data (not tracked in git)
├── saved_models/                # Model checkpoints (.pt)
├── runs/                        # Hydra run outputs
├── logs/                        # Per-baseline TensorBoard + JSON metric logs
├── reports/report.pdf           # Full LaTeX write-up
└── plots/                       # Evaluation + architecture visualizations
    ├── architecture/            # D2 source (.d2) + rendered per-baseline diagrams
    └── baseline{1,3,4,5,6,7,8}/ # Four eval plots per baseline: Confusion Matrix,
                                 # Classification Report, PR Curves, mAP & F1
```

</details>

---

## References

- **Project report**: [`reports/report.pdf`](reports/report.pdf) — full write-up with per-baseline analysis and figures.
- Ibrahim, M. S., Muralidharan, S., Deng, Z., Vahdat, A., & Mori, G. (2016). *A Hierarchical Deep Temporal Model for Group Activity Recognition*. **CVPR 2016**. [PDF](https://www.cs.sfu.ca/~mori/research/papers/ibrahim-cvpr16.pdf).
- Journal extension with group-style (team-split) pooling: [arXiv:1607.02643](https://arxiv.org/abs/1607.02643) — source of the B1–B8 baseline ablation and the accuracy numbers cited above.
