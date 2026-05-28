# ECO-CrisisPrompt Full Experiment Runner
# Run this script to execute all remaining prompt optimization experiments.

$ErrorActionPreference = "Continue"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# Set Environment Variables
$env:OLLAMA_NATIVE = "1"
$env:OPENAI_API_KEY = "local"
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"

# ─── PART 1: TextGrad-ECO Remaining Matrix ───
Write-Host "=== Starting TextGrad-ECO Experiments ===" -ForegroundColor Green

Write-Host "Running TextGrad-ECO: humaid_standard (27b -> 2b)..."
python "$ProjectRoot\scripts\run_textgrad_eco.py" --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:2b --max-iterations 5 --max-samples 500 --patience 2

Write-Host "Running TextGrad-ECO: humaid_standard (27b -> 0.8b)..."
python "$ProjectRoot\scripts\run_textgrad_eco.py" --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:0.8b --max-iterations 5 --max-samples 500 --patience 2

Write-Host "Running TextGrad-ECO: humaid_standard (27b -> 9b)..."
python "$ProjectRoot\scripts\run_textgrad_eco.py" --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:9b --max-iterations 5 --max-samples 500 --patience 2


# ─── PART 2: SA-ECO Experiment Matrix ───
Write-Host "=== Starting SA-ECO Experiments ===" -ForegroundColor Green

Write-Host "Running SA-ECO: humaid_standard (27b -> 4b)..."
python "$ProjectRoot\scripts\run_sa_eco.py" --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500

Write-Host "Running SA-ECO: cb_humanitarian (27b -> 4b)..."
python "$ProjectRoot\scripts\run_sa_eco.py" --task cb_humanitarian --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500

Write-Host "Running SA-ECO: cb_informativeness (27b -> 4b)..."
python "$ProjectRoot\scripts\run_sa_eco.py" --task cb_informativeness --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500


# ─── PART 3: MCTS-ECO Experiment Matrix ───
Write-Host "=== Starting MCTS-ECO Experiments ===" -ForegroundColor Green

Write-Host "Running MCTS-ECO: humaid_standard (27b -> 4b)..."
python "$ProjectRoot\scripts\run_mcts_eco.py" --task humaid_standard --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500

Write-Host "Running MCTS-ECO: cb_humanitarian (27b -> 4b)..."
python "$ProjectRoot\scripts\run_mcts_eco.py" --task cb_humanitarian --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500

Write-Host "Running MCTS-ECO: cb_informativeness (27b -> 4b)..."
python "$ProjectRoot\scripts\run_mcts_eco.py" --task cb_informativeness --optimizer-model qwen3.5:27b --evaluator-model qwen3.5:4b --max-iterations 5 --max-samples 500

Write-Host "=== All ECO Prompt Optimization Experiments Completed ===" -ForegroundColor Green
