# SynthBench

**When does LLM-generated training data help a small classifier?**

SynthBench is a small benchmark that keeps the student model and a real, labeled test set fixed and changes only the training data. Each training set is scored by how well the fixed student does on the test set. The questions it answers:

- Which local LLM (via Ollama) generates the most useful training data? (Q1)
- Which generation method works best: zero-shot, zero-shot with topics, few-shot, or few-shot with retrieved examples (RAG)? (Q2)
- Does filtering help, compared with dropping the same number of items at random? (Q3)
- Is LLM generation better than cheap augmentation (word dropout / swap)? (Q4)
- Is a small model trained on synthetic data better than asking the LLM directly? (Q5)
- Does reusing synthetic data as the next round's seed examples lose diversity? (Q6, optional)

Tasks: AG News (news topics, 4 classes) and SST-2 (movie-review sentiment, 2 classes), with only a handful of real labeled examples per class.

Full design, hypotheses and pre-registered decisions: [`docs/PLAN.md`](docs/PLAN.md). How the plan was reviewed and changed: [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md).

## For graders: four ways to check this project

| Option | Needs | Time | Command |
|---|---|---|---|
| **A. Browse the results** | Python only (no Ollama, no models) | 2 min | `streamlit run app.py` |
| **B. Run the pipeline offline** | Python only | about 2 min | `python run.py demo --mode mock` |
| **C. Small real run** | Ollama + `llama3.2:3b` (about 2 GB) | 5-10 min | `python run.py demo --mode real` |
| D. Full reproduction | Ollama + 5 models, about 10 GB | about 5 h | see *Running the experiments* |

Setup for A to C:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- **A** opens a results browser: the pre-registered comparisons, all figures and tables, and a viewer for every synthetic dataset with its data card and which items the filter kept. All results from the full run ship with the repo (`results/`, `runs/`, `cache/synth/`, `cache/raw/`), so nothing has to be rerun.
- **B** runs generate → filter → train → score end to end with a fake LLM, hashed embeddings and a tiny random DistilBERT. Its numbers are meaningless by design; it shows the code runs.
- **C** generates 60 real items per task with one local model and trains the MiniLM student (add `--distilbert` for the main student, a few minutes more). The first run downloads the AG News and SST-2 CSVs from GitHub and MiniLM from Hugging Face.

Demo outputs go to `demo_mock/` and `demo_real/`; the main results are never overwritten. The full report, with methods, figures and every number, is in the submission as a PDF.

## Pipeline

```mermaid
flowchart TD
    R["Real examples R<br/>10/class AG News, 25/class SST-2"] --> G["Generate 500 items<br/>5 local LLMs x 4 prompt methods"]
    G --> P["Parse + retry<br/>(LangGraph)"]
    P --> F["Filter (dedup + TF-IDF check)<br/>or size-matched random drop"]
    F --> T["Train fixed student on R + synthetic<br/>DistilBERT 300 steps / MiniLM + LR"]
    R -. always kept .-> T
    T --> S["Score on the fixed real test set<br/>change vs R only, 95% paired bootstrap, PGR"]
    X["Real test set<br/>never in any prompt"] --> S
```

## Key results

![Gain by generator](docs/figures/gain_by_generator.png)

![SST-2 real-label equivalence](docs/figures/sst2_real_label_equivalence.png)

- **SST-2 (sentiment):** every generator helped. DistilBERT went from 0.755 (50 real) to 0.796-0.820 with 500 synthetic items; 500 synthetic sentences did the work of about 320-640 real labels.
- **AG News (news topics):** no generator helped and Qwen 2.5 3B hurt (-3.6 points). The loss is in Sci/Tech: the generated news is from the 2020s, the dataset from 2004 (exploratory; an era-matched follow-up is in `results/exploratory.md`).
- **Generator size and the generator's own accuracy did not predict data usefulness** (Llama 3.2 1B was as useful as 3B).
- **Filtering with a checker trained on the few real examples did no better than random removal.**
- **For sentiment, the LLM answering directly (0.904) beat the student trained on its data (0.803);** for news topics the student won by 18.6 points.

All numbers come from `results/` (pre-registered comparisons in `results/primary.md`). Figures are made with `python make_figures.py results docs/figures`.

## Requirements

- macOS on Apple Silicon (tested target) or Linux; DistilBERT uses MPS/CUDA if available, otherwise CPU
- Python 3.12 (3.11–3.13 should work)
- [Ollama](https://ollama.com) running locally
- About 10 GB free disk (Ollama models ~7 GB, Hugging Face models ~350 MB, data ~40 MB)
- Internet for the first setup (GitHub for datasets, Hugging Face for models, Ollama registry)

## Quick start

```bash
git clone <this repo>
cd synthbench
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests            # parser tests should pass

# start the Ollama app (or `ollama serve`), then pull the generators named in config.yaml
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull gemma3:4b
ollama pull llama3.2:1b
ollama pull qwen2.5:7b

python run.py setup                  # datasets + distilbert-base-uncased + all-MiniLM-L6-v2, checks Ollama
python run.py pilot                  # chooses k (real examples per class) on a train-only validation split
python run.py smoke --n 50           # 50 items per generator; READ the printed samples before going on
```

On macOS you can also double-click `step1_setup_and_smoke.command`, then (after reading the smoke samples) `step2_run_all.command`, which runs every stage below in priority order and logs to `logs/step2.log`. It does all of the above (it creates the venv, starts Ollama if needed, pulls the models) and writes its output to `logs/step1.log`.

## Running the experiments

Long runs should go under `caffeinate -dims` (macOS) so the machine doesn't sleep. Every command can be resumed: rerun it and it continues from its cache.

```bash
# Minimum viable result: G2 few-shot on both tasks -> filter -> train -> analyze
caffeinate -dims python run.py mvr

# More generators and methods
caffeinate -dims python run.py generate --plan must      # + G1, G3 few-shot
caffeinate -dims python run.py generate --plan should    # + zero-shot / topics / RAG for G2
python run.py filter                                      # dedup + label check + random-drop control
python run.py train --tier minilm                         # fast student, full grid (seconds per run)

# After generation has finished (Ollama and GPU training compete for memory)
caffeinate -dims python run.py llm-baseline --slot G2    # Q5: the LLM classifies the test set itself
caffeinate -dims python run.py train --tier distilbert --seeds 0 1   # main student, pre-registered subset

python run.py analyze                                     # writes results/
python make_figures.py results docs/figures             # README figures
streamlit run app.py                                      # results browser + live demo
```

Optional ("could" tier): `generate --plan could` (second generation seed), `filter --llm-check` (LLM label checker), `q6` (drift experiment), `llm-baseline --slot all`, `train --tier distilbert` with all seeds.

Run `python run.py status` to see what has been generated and trained so far. `python run.py -h` lists all commands.

## Configuration

Everything lives in `config.yaml`: generator slots (`G1`, `G2`, `G3`; G2 is the pre-registered generator for Q2), `checker_llm`, synthetic budget (`n_synth`), sampling settings, student hyperparameters (DistilBERT trains for exactly 300 steps in every condition), and seeds. Set the generator slots **before** generating anything. `k` is written by `python run.py pilot` and should not be edited by hand afterwards.

## Outputs

| Path | Contents |
|---|---|
| `data/<task>/` | frozen splits: `test`, `R` (the few real examples), `R_ref` (2,000 real, reference only), pilot and curve sets |
| `cache/raw/` | every raw LLM response, with prompt, seed and timing |
| `cache/synth/` | synthetic datasets (JSONL), data cards, filter reports, filtered and random-drop sets |
| `runs/<run_id>/` | metrics and test predictions for each training run |
| `results/primary.md` | the six pre-registered comparisons (P1–P6) with paired-bootstrap CIs |
| `results/pgr_and_deltas.csv` | accuracy change vs. the real-only baseline, and PGR (omitted when the gap is < 3 points) |
| `results/real_label_equivalence.csv` | "500 synthetic ≈ N real labels" |
| `results/intrinsic.csv`, `filter_by_class.csv` | diversity, duplicates, seed copying, test overlap, label-leakage words, what the filter removed per class |
| `results/*.png` | figures |

## Code layout

```
run.py            command line (setup, pilot, smoke, generate, filter, train, llm-baseline, q6, analyze, status, mvr)
app.py            Streamlit app
config.yaml       all settings
sb/data.py        datasets and frozen splits
sb/prompts.py     every prompt, with ids
sb/parse.py       cleans messy small-model output (unit-tested in tests/)
sb/llm.py         Ollama via LangChain; MockLLM for offline tests
sb/generate.py    LangGraph call graph (generate -> parse -> conditional retry) and resumable generation loop
sb/filters.py     dedup + TF-IDF label check trained on R only + size-matched random drop; optional LLM checker
sb/conditions.py  training-data conditions (R, R_ref, R+aug500, R+S, R+S_filtered, R+S_randomdrop, ...)
sb/students.py    MiniLM + logistic regression, DistilBERT, TF-IDF checker
sb/train.py       training grids and LLM baselines
sb/analyze.py     comparisons, PGR, intrinsic metrics, figures
```

## Offline test mode

Set `mock: true` and `embed_backend: hash` in a copy of `config.yaml` and set `distilbert.model: tiny-random` to run the whole pipeline without Ollama or downloaded models. Mock output is tagged `MOCK` in every file name and is never a real result.

## Notes

- All synthetic text is machine-generated and is marked as such in every file and in the app.
- MiniLM + logistic regression is deterministic, so it runs with one seed; its variance comes from subsampling the synthetic set and from the second generation seed.
- With `OLLAMA_NUM_PARALLEL` > 1 Ollama output is not bit-reproducible even with fixed seeds; reproducibility comes from `cache/raw/`.
- Datasets are downloaded from public GitHub mirrors of AG News and sentence-level SST-2; see `sb/data.py`.
