#!/bin/bash
# SynthBench step 1: environment, models, data, pilot, smoke test. Safe to rerun.
# Output is also saved to logs/step1.log
cd "$(dirname "$0")"
exec > >(tee -a logs/step1.log) 2>&1
set -e
echo "=== step 1 started $(date)"
sw_vers -productVersion; uname -m
PY=""
for c in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3.11 python3.13; do
  if command -v $c >/dev/null 2>&1; then PY=$c; break; fi
done
if [ -z "$PY" ] && command -v brew >/dev/null 2>&1; then brew install python@3.12 && PY=/opt/homebrew/bin/python3.12; fi
if [ -z "$PY" ]; then echo "No Python 3.11-3.13 found. Install python@3.12 (brew) and rerun."; exit 1; fi
echo "using $PY ($($PY --version))"
[ -d .venv ] || $PY -m venv .venv
echo "(venv ready; reinstall is quick if already done)"
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m pytest -q tests
echo "=== making sure the Ollama server is running"
if ! curl -s http://localhost:11434/api/version >/dev/null; then
  open -a Ollama 2>/dev/null || true
  for i in $(seq 1 20); do curl -s http://localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
if ! curl -s http://localhost:11434/api/version >/dev/null; then
  echo "starting 'ollama serve' in the background (log: logs/ollama_serve.log)"
  nohup ollama serve > logs/ollama_serve.log 2>&1 &
  for i in $(seq 1 20); do curl -s http://localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
curl -s http://localhost:11434/api/version || { echo "Ollama server still not reachable. Open the Ollama app and rerun."; exit 1; }
echo
echo "=== pulling Ollama models"
for m in $(python -c "import yaml;c=yaml.safe_load(open('config.yaml'));print(' '.join(sorted(set(c['generators'].values())|{c['checker_llm']})))"); do
  ollama pull $m || echo "PULL FAILED: $m"
done
ollama list
python run.py setup
python run.py pilot
python run.py smoke --n 50
echo "=== step 1 finished $(date). Read the smoke samples above before step 2."
