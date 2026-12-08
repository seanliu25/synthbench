#!/bin/bash
# SynthBench step 3 (overnight): follow-up experiments, most valuable first. Safe to stop and rerun.
# Output also in logs/step3.log. Results are rewritten in results/ (exploratory.md holds the new analyses).
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/step3.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1
if ! curl -s http://localhost:11434/api/version >/dev/null; then
  open -a Ollama 2>/dev/null || (nohup ollama serve > logs/ollama_serve.log 2>&1 &)
  for i in $(seq 1 20); do curl -s http://localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
stage() { echo; echo "######## $(date +%H:%M:%S) $*"; caffeinate -dims python run.py "$@" || echo "!!!!!!!! STAGE FAILED: $*"; }
echo "=== step 3 started $(date)"
# E1: era-matched generation (tests the "2004 vs 2020s news" explanation)
stage generate --plan era
stage filter
stage train --tier minilm
# E2: LLM few-shot baseline with an 8k context window
stage llm-baseline --slot G2 --mode fewshot8k
# E1 on the main student, then the third DistilBERT seed for the pre-registered subset
stage train --tier era
stage train --tier distilbert
stage analyze
# E3: second independent generation (generation variance)
stage generate --plan could
stage filter
stage train --tier minilm
stage train --tier distilbert
stage analyze
# Q6: recursive-seeding drift (optional)
stage q6
stage filter
stage train --tier minilm
stage analyze
echo "=== step 3 finished $(date)"
