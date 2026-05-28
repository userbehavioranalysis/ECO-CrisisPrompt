#!/usr/bin/env python
"""ECO-CrisisPrompt smoke test."""
import sys
sys.path.insert(0, '.')
from src.optimizers.eco_crisis_prompt import ECOCrisisPromptOptimizer, ECOCrisisPromptConfig
from src.utils.cost import LLMClient
from src.datasets.schema import CrisisSample
from src.utils.io import read_jsonl

# Load samples
test_samples = [CrisisSample(**d) for d in read_jsonl('outputs/samples/humaid_test.jsonl')[:20]]
train_samples = [CrisisSample(**d) for d in read_jsonl('outputs/samples/humaid_train.jsonl')[:100]]
dev_samples = [CrisisSample(**d) for d in read_jsonl('outputs/samples/humaid_dev.jsonl')[:50]]

client = LLMClient(model='qwen3.5:27b', api_key='local', base_url='http://localhost:11434/v1')
config = ECOCrisisPromptConfig(max_iterations=1, beam_width=2, train_batch_size=20, dev_batch_size=30)
opt = ECOCrisisPromptOptimizer(client=client, config=config)

print('Starting ECO-CrisisPrompt smoke test (1 iteration, 20 samples)...')
result = opt.optimize(train_samples=train_samples, dev_samples=dev_samples, task_name='humaid_standard', use_cache=True)
print(f'Initial reward: {result["initial_score"]:.4f}')
print(f'Best reward: {result["best_score"]:.4f}')
print(f'Improvement: {result["improvement"]:.4f}')
print(f'Error taxonomy log entries: {len(result["error_taxonomy_log"])}')
print('SMOKE TEST PASSED')