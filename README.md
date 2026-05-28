# ECO-CrisisPrompt

ECO-CrisisPrompt is a local-LLM prompt optimization toolkit for disaster social media classification. It includes dataset adapters, baseline models, prompt optimization methods, evaluation utilities, result tables, split IDs, and text-free prediction artifacts.

## Repository Layout

```text
src/                         Core Python package
scripts/                     Experiment and utility scripts
configs/                     Model and training configuration
data/dataset_terms/          Dataset readme/license files from the original providers
data/derived/splits/         ID-only event-held-out split files
data/derived/stats/          Dataset statistics and evaluation statistics
data/derived/predictions_public/
                             Text-free prediction artifacts with IDs and labels
results/tables/              Aggregate result tables
results/run_artifacts/       Metric JSON files and selected prompt components
```

Raw social media text is not redistributed in this repository. Place downloaded datasets under `datasets/` as described in `data/README.md`.

## Setup

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

For local LLM runs through Ollama:

```powershell
$env:OPENAI_API_KEY = "local"
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:OLLAMA_NATIVE = "1"
```

The formal local runs used Qwen models served by Ollama, for example `qwen3.5:27b`, `qwen3.5:4b`, `qwen3.5:9b`, `qwen3.5:2b`, and `qwen3.5:0.8b`.

## Data Preparation

After downloading the datasets from their original providers, place them in this structure:

```text
datasets/
  humaid/
    events_set1/
    all_combined/
    event_type/
  crisisbench/
    data/
      all_data_en/
```

Then generate standardized samples and statistics:

```powershell
python scripts/inspect_datasets.py
```

## Common Runs

Traditional baselines:

```powershell
python scripts/run_traditional_baselines.py
```

Neural baselines:

```powershell
python scripts/run_neural_baselines.py --config configs/neural_baselines.yaml
```

LLM prompt baselines:

```powershell
python scripts/run_llm_baselines.py --model qwen3.5:27b --max-samples 500
```

ECO-CrisisPrompt:

```powershell
python scripts/run_eco_crisisprompt.py --task humaid_standard --model qwen3.5:27b --max-samples 500 --max-iterations 5
```

Scale-decoupled variants:

```powershell
python scripts/run_textgrad_eco.py --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-samples 500
python scripts/run_sa_eco.py --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-samples 500
python scripts/run_mcts_eco.py --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-samples 500
```

Significance and stability checks:

```powershell
python scripts/run_significance_tests.py --n-bootstrap 1000
python scripts/run_prompt_stability.py --tasks humaid_standard cb_humanitarian cb_informativeness --methods ECO-CrisisPrompt zero_shot ProTeGi --max-samples 100
```

## Included Public Artifacts

`data/derived/predictions_public/` contains JSONL files with fields such as `id`, `gold_label`, `pred_label`, `confidence`, `parse_success`, `event`, `strategy`, and `probabilities`. Text fields, raw model outputs, and free-text rationales have been removed.

`results/tables/` contains the aggregate CSV tables used to compare traditional, neural, LLM prompting, prompt optimization, ECO, cross-event, stability, and significance results.

