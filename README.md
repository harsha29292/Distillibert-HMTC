# DB-BHCN + CAHI

DB-BHCN + CAHI is a DistilBERT-based hierarchical product classifier for the Walmart 30k catalogue. It predicts both the Level-1 and Level-2 category for a product name, and adds CAHI, a confidence-aware abstention rule that can stop the model from guessing when it is uncertain.

## What is in this repo

| Area | File(s) | Purpose |
|---|---|---|
| Training | [train.py](train.py), [src/loss.py](src/loss.py), [src/model.py](src/model.py) | Fine-tune DB-BHCN and evaluate it |
| Inference | [run.py](run.py), [src/inference.py](src/inference.py) | Interactive or one-shot predictions |
| Data | [src/dataset.py](src/dataset.py), [data/](data/) | Dataset loading and label preparation |
| Reporting | [make_ppt.py](make_ppt.py), [outputs/](outputs/) | Presentation generation and saved artifacts |
| Notes | [LEARNING_GUIDE.md](LEARNING_GUIDE.md) | Full project walkthrough |

## Highlights

- Hierarchical prediction with parent-child consistency checks.
- Confidence-aware abstention at both levels through CAHI.
- DistilBERT backbone tuned for a lightweight GPU budget.
- Saved training artifacts for analysis, comparison, and presentation.

## Quick start

1. Create and activate your Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure the Walmart dataset is available under `data/walmart/`.
4. Train the model:

```bash
python train.py
```

5. Run an interactive prediction demo:

```bash
python run.py
```

6. Generate the slide deck:

```bash
python make_ppt.py
```

## Outputs

Training and evaluation write files into `outputs/`, including:

- `best_model.pt`
- `training_log.csv`
- `threshold_sweep.csv`
- `test_predictions.csv`
- `final_results.csv`

The repo also generates figures and presentation files during analysis, but those are ignored by Git so the working tree stays clean.

## Learning path

If you want the full explanation of the model, data flow, metrics, and design choices, start with [LEARNING_GUIDE.md](LEARNING_GUIDE.md).

## Project structure

```text
.
├── config.py
├── train.py
├── run.py
├── make_ppt.py
├── src/
├── data/
├── outputs/
└── notebooks/
```

## Notes

- The code is configured to fall back to CPU if CUDA is unavailable.
- Paths in `config.py` are relative to the project root, so commands should be run from the repository root.
- The `outputs/` directory is intentionally treated as generated content.
