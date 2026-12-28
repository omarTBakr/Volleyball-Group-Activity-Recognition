# Software engineering docs

UML for the volleyball group activity project, written in PlantUML. Every `.puml` has its rendered
`.png` next to it. Update the diagrams in the same change as the code they describe.

## Rendering

```bash
software_engineering/render.sh                       # every diagram
software_engineering/render.sh 4_class_diagrams/data.puml
```

Needs `java` and graphviz (`dot`). The first run downloads a pinned PlantUML jar, checked against its
SHA-256, into `.tools/` (gitignored). Set `PLANTUML_JAR` to use another jar. `_style.iuml` holds the
shared look.

## 1. User stories

- [Epic 1 — Data pipeline](1_user_stories/01_data_pipeline.png)
- [Epic 2 — Training the baselines](1_user_stories/02_training.png)
- [Epic 3 — Evaluation](1_user_stories/03_evaluation.png)
- [Epic 4 — Inference and demo](1_user_stories/04_inference.png)

## 2. Use case diagrams

- [Inference — use cases](2_use_case_diagrams/inference.png)
- [System overview — use cases](2_use_case_diagrams/system_overview.png)
- [Training and evaluation — use cases](2_use_case_diagrams/training_and_evaluation.png)

## 3. Sequence diagrams

- [B10 — feature cache and training](3_sequence_diagrams/b10_training.png)
- [Predicting a clip through the API](3_sequence_diagrams/clip_prediction.png)
- [Evaluating a checkpoint](3_sequence_diagrams/evaluation.png)
- [Two-stage training (B5–B8)](3_sequence_diagrams/staged_training.png)
- [Whole system — from raw data to a prediction](3_sequence_diagrams/system_overview.png)

## 4. Class diagrams

- [Data layer](4_class_diagrams/data.png)
- [B8 and B10 models](4_class_diagrams/hierarchical_models.png)
- [Inference and API](4_class_diagrams/inference.png)
- [Whole system](4_class_diagrams/system_overview.png)
- [Training and evaluation](4_class_diagrams/training_and_evaluation.png)
