#!/bin/bash
# SynthBench step 2: the whole experiment in priority order (MVR -> Must -> Should).
# Safe to stop and rerun: every stage resumes from its cache. Output also in logs/step2.log
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/step2.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1
if ! curl -s http://localhost:11434/api/version >/dev/null; then
  open -a Ollama 2>/dev/null || (nohup ollama serve > logs/ollama_serve.log 2>&1 &)
  for i in $(seq 1 20); do curl -s http://localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
stage() { echo; echo "######## $(date +%H:%M:%S) $*"; caffeinate -dims python run.py "$@" || echo "!!!!!!!! STAGE FAILED: $*"; }
echo "=== step 2 started $(date)"
# --- Minimum viable result
stage generate --plan mvr
stage filter
stage train --tier mvr
stage analyze
# --- Must: other generators + fast student grid
stage generate --plan must
stage filter
stage train --tier minilm
stage analyze
# --- Should: other generation methods, LLM baselines, main student
stage generate --plan should
stage filter
stage train --tier minilm
stage llm-baseline --slot G2
stage train --tier distilbert --seeds 0 1
stage analyze
echo "=== step 2 finished $(date)"
