# Data Layout

This directory contains redistributable derived artifacts and dataset-use notes.

## What Is Included

```text
dataset_terms/       Readme and license/terms files from the local dataset copies
derived/splits/      ID-only HumAID leave-one-event-out split files
derived/stats/       Dataset statistics, label distributions, cost summaries, and tests
derived/predictions_public/
                     Prediction JSONL files with raw text and raw model output removed
```

The prediction artifacts keep IDs, gold labels, predictions, confidence fields, parse flags, events, strategies, and model metadata where available.

## What Is Not Included

Raw tweet text is not included. The HumAID terms allow sharing tweet IDs but require keeping dataset contents confidential. CrisisBench also points users to its provider terms. Download the datasets from their original providers before rerunning experiments that require raw text.

Expected local paths after download:

```text
datasets/humaid/events_set1/
datasets/humaid/all_combined/
datasets/humaid/event_type/
datasets/crisisbench/data/all_data_en/
```

## Rebuilding Derived Samples

After placing the raw datasets under `datasets/`, run:

```powershell
python scripts/inspect_datasets.py
```

This generates standardized JSONL samples, label distributions, event distributions, and ID-only held-out splits under `outputs/`.

