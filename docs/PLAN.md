# Final Project Plan — SynthBench

**Course:** MPCS 57200 Generative AI (Spertus), Autumn 2026
**Due:** Wednesday Dec 9, 2026, 5:30 (Gradescope)
**Working title:** *When Does Synthetic Data Help? Benchmarking Local LLMs as Training-Data Generators Under Label Scarcity*

---

## 1. Research question

When only a handful of labeled examples exist, can a small local LLM generate training data that a small classifier can learn from — and which generator, generation method and filtering step make that data most useful?

"Useful" is defined operationally by a benchmark: a **fixed student model** and a **fixed real test set**; only the training data changes. The value of a dataset is the test score it produces.

### Sub-questions
| # | Question | Compared |
|---|---|---|
| Q1 | Which generator produces the most useful data? | 3 local Ollama models, same prompt, same seeds, same count |
| Q2 | Which generation method is best? | zero-shot, zero-shot+topics, few-shot (random seeds), few-shot with retrieved seeds (RAG) |
| Q3 | Does filtering help? | raw vs filtered (dedup + label check by a fixed TF-IDF+LR classifier trained on R) vs size-matched random drop |
| Q4 | Is LLM generation better than cheap augmentation? | vs. shuffle/word-dropout (EDA-style) baseline built from the same seeds |
| Q5 | Is the trained student better than just asking the LLM? | DistilBERT trained on synthetic data vs. the generator LLM classifying zero-shot (ZeroGen-style) |
| Q6 (stretch) | Does recursive seeding drift? | generation k uses synthetic samples from generation k−1 as few-shot seeds, 3 rounds; **control chain** reseeds from R every round; compare slopes of diversity and accuracy. Honestly labeled as *recursive-seeding drift*, NOT model collapse (the generator's weights are never retrained). |

### Hypotheses (stated before running)
- **H1** Generators differ in usefulness, and the ranking does not simply follow their own zero-shot accuracy (AgoraBench).
- **H2** few-shot and topic methods > plain zero-shot (more diverse, closer to the real distribution).
- **H3** filtering beats a size-matched random drop on AG News; on SST-2 (subjective) the gain is smaller or absent.
- **H4** LLM generation > shuffle/word-dropout augmentation at equal size.
- **H5** synthetic data helps more on AG News (objective) than SST-2 (subjective).
- **H6** student on R+S ≥ generator zero-shot; ≈ or < generator few-shot.

### Pre-registered decisions (fixed now, never chosen by test score)
- **Q1 prompt** = few-shot with random seeds (method 3). Q2's method-3 cell reuses this data.
- **Q2 generator** = generator slot G2 in `config.yaml` (fixed before any result is seen; Q1's ranking is not used to pick it).
- **DistilBERT subset**: base `R`, reference `R_ref`, `R+aug500`; for every Q1 generator and every Q2 method: `R+S` and `R+S_filtered`; for the 3 Q1 generators also `R+S_randomdrop` (so Q3 is decided on the main student). Everything else (S-only, bootstraps, volume curve, R-upweight, LLM-checker ablation) runs with MiniLM+LR only.
- **Primary comparisons (one per hypothesis; everything else is labeled exploratory):** P1 (H1) spread of `R+S` across the 3 generators vs. their zero-shot accuracy ranking; P2 (H2) few-shot vs zero-shot, `R+S`; P3 (H3) `R+S_filtered` vs `R+S_randomdrop`; P4 (H4) `R+S` vs `R+aug500`; P5 (H5) PGR/Δacc of G2 few-shot on AG News vs SST-2; P6 (H6) student `R+S` vs G2 zero-shot and few-shot. Many exploratory tests at 95% will produce some false "wins"; only P1–P6 are used for conclusions.
- **Seed reporting:** the spread across training seeds is reported next to every CI; any DistilBERT seed that ends at chance accuracy is flagged and reported, not silently dropped.
- **Decision rule**: "A beats B" only if the 95% CI of the paired bootstrap difference (over test items, pooled across training seeds) excludes 0; otherwise reported as "no detectable difference".

### Scope of conclusions
Two short-text classification tasks, 1–4B local generators, small students, k ∈ {10, 25} real examples per class (chosen by the pilot in §3), one R draw for the synthetic experiments. No claims about LLM pre-training or large-scale fine-tuning.

## 2. Prior work we build on
- **AgoraBench** (Kim et al., ACL 2025): only the generator varies; fixed student + benchmark; metric PGR; intrinsic metrics (diversity via embedding cosine, quality, perplexity); generator problem-solving ability does not predict data quality; small models can be the most cost-efficient generators.
- **Li et al. 2024** (Microsoft, arXiv 2407.12813): synthetic data for text classification; zero-shot least diverse; ~100 real examples + synthetic gives large gains; gains biggest in low-resource; label-leakage warning; test small batch before scaling.
- **Z. Li, Zhu, Lu & Yin 2023 (arXiv 2310.07849)**: task subjectivity hurts synthetic-data usefulness → we use one objective (AG News) and one subjective (SST-2) task.
- **ZeroGen** (EMNLP 2022): tiny task model trained on generated data can beat the generator's zero-shot.
- **Kazdan/Schaeffer et al. 2024** ("Collapse or Thrive"): replace → collapse, accumulate → stable (background for Q6 + responsible-AI section).
- **DataDreamer** (ACL 2024): reproducibility practices — cache all outputs, fingerprints, data cards.

## 3. Data and splits (fixed before anything else)
| Dataset | Classes | Test set | Seed pool | Reference pool |
|---|---|---|---|---|
| AG News | 4 (World, Sports, Business, Sci/Tech) | 1,000 from official test (250/class, fixed seed) | from official train | from official train |
| SST-2 (GLUE) | 2 (neg, pos) | official validation, 872 (test labels are hidden) | from official train | from official train |

- **Data source:** primary = plain CSVs from GitHub (AG News: mhjabreel/CharCnn_Keras, 120k train / 7.6k test; SST-2 sentence-level: YJiangcm/SST-2-sentiment-analysis, 6,920 train / 872 dev used as test). Sentence-level SST-2 avoids GLUE's phrase fragments ("a gorgeous"). HF `datasets` is the fallback; if GLUE SST-2 train is used, items < 5 words are dropped.
- **Real-small set R** (what the "user" has): k per class, k chosen by a **pilot before any synthetic data**: on a validation split carved from train (never the test set), MiniLM+LR is trained on k ∈ {10, 25} per class and on 2,000; pick the largest k whose gap to 2,000 is ≥ 8 accuracy points, else k = 10. Reason: the feasibility test found that with strong frozen embeddings the AG News gap at 25/class can be only ~3–5 points — the same size as test noise — which would make PGR meaningless. k is fixed per task after the pilot and recorded.
- Pilot sets: a pilot validation set (1,000, balanced) and a pilot 2,000 set, both drawn from train with a separate seed and disjoint from R, R_ref and the test set. The pilot uses MiniLM+LR because it takes seconds; the PGR gate in §6 is then checked separately for each student.
- R is sampled once per task with seed 0 and frozen; R is the ONLY real data any generation, retrieval or filtering step may see. Variation across R draws is measured for the `R`-only baseline (3 draws) and reported, since generating synthetic data for 3 R draws is outside the time budget (stated as a limitation).
- **Reference set R_ref**: 2,000 real train examples (balanced), disjoint from R. Used ONLY to train the upper-bound reference student for PGR, and for an *offline* analysis metric (label fidelity, §6). Never used by the generation pipeline or the filter.
- No dev set is used for model selection; students train for a fixed number of steps/epochs decided in advance → nothing tuned on test.
- Test items are never used in any generation, retrieval or filter prompt (the only LLM contact with test items is the Q5 classification baseline). A contamination check (§6) verifies synthetic text has no high n-gram overlap with test items.

## 4. Generation
- **Generators (Q1):** three small Ollama models available on the Mac, chosen at run time from what is installed/pullable, target 1–4B class (e.g. `llama3.2:3b`, `qwen2.5:3b` or `qwen3:4b`, `gemma3:4b`; the already-installed `Llama-3.2-1B-Instruct` is a fallback). Same size class keeps it a fair comparison and fits a laptop.
- **Methods (Q2), run with the pre-registered generator G2 on AG News + SST-2.** All methods share one template skeleton and the same instructions; few-shot variants both use k=3 examples, and each R item is used as an example roughly equally often (round-robin anchors) so the two few-shot methods differ only in *which* examples are grouped together. Findings are described as "real-example conditioning" effects; seed-copying and diversity metrics are used to explain differences, not to claim "retrieval helps" by itself.
  1. zero-shot: label name + task description
  2. zero-shot + topics: label + a sub-topic sampled from a topic list the generator itself writes once per label (Li et al.)
  3. few-shot: 3 examples of the label randomly sampled from R
  4. few-shot RAG: pick an anchor from R, retrieve its 3 nearest neighbours in R (same label) by embedding → examples; rotating anchors spreads coverage
- **Prompt:** free-form text output (AgoraBench found JSON hurts), one example per line with a simple delimiter; label-conditioned (label never written into the text; leakage words checked).
- **Settings:** temperature 0.9, top_p 0.95, fixed Ollama `seed` per call (call index), num_predict capped. Higher temperature than AgoraBench is deliberate: classification data needs diversity; documented as a choice.
- **Budget:** 500 synthetic examples per (generator, method, dataset), balanced across classes. Volume curve from subsets {100, 250, 500} — no extra generation.
- **Implementation:** LangChain `ChatOllama` + prompt templates; a LangGraph graph `plan_batch → generate → parse → validate → store` with retry on parse failure. All raw outputs cached to JSONL with metadata (model, digest, prompt id, temperature, seed, timestamp).

## 5. Filtering (Q3) — may use only R and LLMs, never R_ref
1. parse/length sanity (drop empty, too short, prompt echoes)
2. exact + near-duplicate removal (embedding cosine > 0.95, against other synthetic and against R)
3. Label check with **one fixed checker for all synthetic data** (so filtering is not confounded with which checker was used):
   - primary, non-LLM: **TF-IDF+LR trained on R only** (allowed: uses only R). A different model family from both students on purpose: a MiniLM checker would only keep items the MiniLM student already agrees with, making Q3 self-confirming. Drop an item if p(intended label) < 1/C (0.25 for AG News, 0.5 for SST-2), so the filter is equally strict relative to chance on both tasks.
   - secondary: one fixed LLM checker (config slot `checker_llm`, same for every dataset), run on 2 configs (G2 few-shot, both tasks) — reported for agreement with the primary checker and used as an alternate filter in a MiniLM+LR ablation on those 2 configs

**Size-matched control:** for every filtered set, build `S_randomdrop` by randomly removing the same number of items from each class. Filtering "helps" only if `R+S_filtered` beats `R+S_randomdrop` under the decision rule.

Report how many items each stage removes, per class and per subtopic (to see if filtering skews the data).

## 6. Evaluation (the benchmark)
**Student models (fixed):**
- Main: `distilbert-base-uncased`, max_len 128, lr 5e-5, batch 16, **exactly 300 optimizer steps for every condition** (small sets are cycled for as many epochs as needed) so every condition gets equal compute and the small-R baseline is not under-trained; linear warmup 10%; AdamW; seeds {0,1,2}. Stated as a design choice in the report.
- Secondary (fast, stable): frozen sentence embedding (`all-MiniLM-L6-v2`) + logistic regression. Used for the full grid and as a sanity check that conclusions do not depend on the student.

**Training-data conditions per dataset:**
- `R` only (base) · `R_ref` (reference) · `R + aug500` (Q4: exactly 500 shuffle/word-dropout examples, class-balanced; each R item is augmented ⌊500/(C·k)⌋ or ⌈500/(C·k)⌉ times)
- for each generator/method: `S` only · `R + S` · `R + S_filtered` · `R + S_randomdrop`
- one extra variant on G2 few-shot only: `R_up + S` (R duplicated to 50% of the training set) to test whether real data is drowned out

**Metrics:**
- Accuracy and macro-F1 on the fixed test set, mean ± std over 3 seeds; paired bootstrap CI on test items for comparisons (decision rule above).
- **Generation variance:** one synthetic set per config captures only one draw. Planned (not optional): a **second independent generation** (different Ollama seeds) for G2 few-shot on both tasks, 1,000 extra items, evaluated with both students — this is the honest estimate of draw-to-draw variance. Secondary: for the MiniLM+LR grid each synthetic set is subsampled (5 × 400 of 500); labeled as a lower bound because subsamples overlap.
- **PGR** = (score(cond) − score(R)) / (score(R_ref) − score(R)) × 100, computed per seed and bootstrapped; always reported next to the raw accuracy delta, because PGR is unstable if score(R) is near chance or near score(R_ref). The gate is checked per task *and per student*: if score(R_ref) − score(R) < 3 points for that student, PGR is not reported for it (the pilot targets ≥ 8 points so the gate should rarely trigger).
- LLM baselines (Q5): each generator classifies the test set **zero-shot** and **few-shot with R examples in the prompt** (so the LLM sees the same real data as the student), temperature 0. Limitation noted: AG News / SST-2 are public and may be in the LLMs' pre-training data.
- **Real-data equivalence curve:** MiniLM+LR on k ∈ {10, 25, 50, 100, 250} real examples per class plus the 2,000 reference set (balanced, from train, disjoint from test) → states results as "500 synthetic ≈ N real labels", which makes "useful" concrete.
- **Failure analysis:** confusion matrices for key conditions; ~20 hand-inspected bad synthetic items per config, categorized (wrong label, off-task, copy of seed, leakage word, malformed).
- **Intrinsic (explanatory) metrics:** diversity = 1 − mean pairwise cosine similarity; distinct-2; duplicate rate; class balance after filtering; label fidelity = agreement with the R_ref-trained classifier (analysis only, not used to filter); seed copying = max cosine to any R example; contamination = max 8-gram overlap with test items.
- Relate intrinsic metrics to PGR with per-task scatter plots and Spearman ρ (~6 points per task — descriptive only, no inferential claims; tasks not pooled). "Label fidelity" is described as agreement with a real-data-trained proxy classifier, not ground truth.

## 7. Course techniques used
| Technique | Where |
|---|---|
| Prompt engineering | generation prompts (4 methods), label-check prompt, zero-shot classifier prompt; every version logged |
| RAG | retrieved few-shot seeds (method 4) |
| Embeddings / encoders | retrieval, dedup, diversity metric, MiniLM+LR student |
| Fine-tuning | DistilBERT student = the benchmark |
| LangChain / LangGraph | `ChatOllama` + prompt templates; LangGraph is used for what it is good at here — a generate → parse → validate loop with a real **conditional retry edge** when parsing yields too few valid items. Not claimed for more than that. |
| Streamlit | (a) **results browser**: tables, plots, per-config sample viewer, data cards; (b) **live demo** on a user's small labeled CSV: generate → filter → MiniLM+LR, reporting diversity, filter removal rates and leave-one-out accuracy on R. The app states plainly that a real user has no R_ref or test set, so it cannot compute PGR; PGR comes from the benchmark study. DistilBERT is not trained in the app. |
| Responsible AI | measured, not decorative: per-class and per-subtopic removal by the filter, per-class accuracy change from synthetic data, label-leakage word rates, Q6 diversity loss; plus provenance/data cards, all synthetic news text marked synthetic and never released as real news, limits of conclusions |

## 8. Reproducibility
- One `config.yaml`; every run writes `runs/<id>/` with config snapshot, metrics JSON, and the exact data file hash.
- Generation cache: rerunning never regenerates existing items.
- Data card per synthetic dataset (generator, digest, prompt, temperature, counts before/after each filter).
- Seeds fixed for sampling R, test subset, Ollama calls, training.
- `make`-style scripts: `prepare_data.py`, `generate.py`, `filter.py`, `train_eval.py`, `analyze.py`, `app.py`.

## 9. Compute budget (Apple Silicon Mac; numbers from the feasibility test)
- **Generation:** 2 tasks × (3 generators + 3 extra methods) = 12 configs × 500 = 6,000 items ≈ 1,200 calls at 5 items/call, ≈ 270k output tokens. Estimated 0.8–3.75 h of output for a 3–4B Q4 model (20–90 tok/s depending on chip) plus prompt processing — an estimate, to be replaced by a measured 50-item pilot.
- **Extra generation:** second generation seed (G2 few-shot, both tasks): 1,000 items. Q6 (if run): G2 × AG News × 2 chains × 3 rounds × 200 = 1,200 items.
- **Label check:** primary checker is TF-IDF+LR (seconds, no LLM calls). The LLM checker runs on 2 configs only (agreement analysis).
- **LLM baselines:** zero-shot + few-shot test classification first for G2 only (2 × 1,872 calls ≈ 20–45 min); other generators only if time allows.
- **Speed-ups:** group calls by model (no model swapping), `OLLAMA_NUM_PARALLEL=2`, `think=False` for any thinking model (otherwise output tokens ~10×), cap `num_predict`.
- **Training:** DistilBERT 300 steps ≈ 1–3 min on MPS (13.5 min on a 2-core CPU in the test sandbox). Pre-registered DistilBERT subset = (3 base + 6 configs × 2 conditions + 3 random-drop + 2 second-generation-seed conditions) × 3 seeds × 2 tasks = **120 runs ≈ 2–6 h**; if the measured time per run is > 1.5 min, use seeds {0,1} (80 runs). MiniLM+LR runs alongside generation; **DistilBERT runs only after generation finishes** (Ollama and MPS training compete for unified memory/GPU). Everything outside the pre-registered DistilBERT subset (S-only, bootstraps, volume curve, real-data curve, R-upweight, LLM-checker ablation) is MiniLM+LR: seconds per run.
- **Robustness:** every long job runs under `caffeinate -dims`; generation appends to the JSONL cache after every call and resumes from it; progress + ETA printed. With `OLLAMA_NUM_PARALLEL=2`, outputs are not bit-reproducible even with seeds — reproducibility comes from the cache, and the report says so.
- **Scope tiers:**
  - **Minimum viable result (must exist Monday night):** both tasks, G2 few-shot, 500 items; conditions R, R_ref, R+aug500, R+S, R+S_filtered, R+S_randomdrop; MiniLM+LR × 3 seeds + DistilBERT seed 0; results table + process log. This alone answers Q3 and Q4.
  - **Must (Monday):** MVR; Q1 (3 generators) on MiniLM+LR; real-data curve; filter removal stats per class; data cards.
  - **Should (Tuesday):** DistilBERT pre-registered subset; Q2 on AG News (SST-2 if time); Q5 for G2; intrinsic metrics + plots; Streamlit results browser; ~20 hand-inspected bad items per config.
  - **Could:** Q2 on SST-2; second generation seed; LLM-checker ablation; R_up; volume curve; Q5 for other generators; Q6; live demo in the app.

## 10. Timeline
- **Sun night:** plan reviewed; code written; whole pipeline tested end-to-end with a mock generator in the cloud.
- **Mon:** Sean runs data prep + generation on the Mac (background); training grid; first results.
- **Tue:** analysis, plots, Streamlit app, report draft (incl. process log and failed attempts).
- **Wed before 5:30:** final checks, zip, Gradescope.

## 11. Risks and fallbacks
| Risk | Fallback |
|---|---|
| Python 3.15 venv | use a **new Python 3.12 venv regardless** (3.15 has wheel risk across langchain/sentence-transformers deps); torch cp315 arm64 wheels need macOS ≥ 14; on macOS 13 use Python 3.12 with `torch==2.11.0` (last release with macOS 11+ arm64 wheels; every later torch needs macOS 14). Use a NEW venv for this project either way (don't break Hw5's) |
| HF models/data must be downloaded on the Mac (blocked in the cloud sandbox) | `setup_models.py` downloads distilbert-base-uncased + all-MiniLM-L6-v2 (~330 MB) first thing Monday; data from GitHub CSVs; if HF is unreachable, student = Ollama `nomic-embed-text` embeddings + LR (or the already-installed bge GGUF) and DistilBERT is dropped |
| Small models write messy output (preambles, numbering, quotes, "Label:" lines, `<think>` blocks) — the mock generator would hide this | robust parser with unit tests on ≥10 hand-written messy fixtures; Monday step 1 = 50-item smoke test per generator and a human reads 10 items before the full run |
| Laptop sleeps / crash mid-run | `caffeinate`, append-per-call cache, resumable scripts |
| AG News gap too small for PGR | k chosen by pilot (§3); PGR gated on gap ≥ 3 points; raw deltas always reported |
| Generation too slow | cut to 300 items/config; drop SST-2 from Q2; drop Q6 |
| Small models output unparseable text | retry with stricter prompt; record failure rate as a finding |
| Results all within noise | report honestly; that itself answers the question ("at this scale, X does not matter") |

## 12. Deliverables
1. Code + README (how to reproduce) + `config.yaml`
2. Synthetic datasets with data cards; results JSON/CSV; plots
3. Streamlit app (SynthBench)
4. Report: question → related work → design → results → what failed and what changed → responsible AI → limitations → conclusion
5. Process log (prompts tried, decisions, reviewer feedback on this plan)
6. **AI-assistance disclosure** in the report: plan drafted with an AI assistant and reviewed by AI reviewer agents (feasibility, logic, verification, adversarial — critiques kept in the process log); all code AI-written; Sean ran every experiment and checked outputs; list of decisions Sean made or changed himself; hypotheses written before any data (who, when). Discussion, conclusions and responsible-AI opinions written by Sean in his own words (course policy: no AI for essay-style opinion).

## 13. Implementation defaults (fixed now so the code doesn't guess)
| Decision | Default |
|---|---|
| Output format | "Write N examples, one per line, no numbering, no labels"; parse by line |
| Items per call | 5; `num_predict` 400 (AG) / 200 (SST-2) |
| Budget | 500 items after parsing, class-balanced; keep calling until quota met, max 3× needed calls, then log shortfall |
| AG News text | title + ". " + description; generated item = one 1–3 sentence news snippet |
| Prompt label names | "world news", "sports", "business", "science and technology"; SST-2 "negative / positive movie review sentence" |
| Leakage words | label names and obvious synonyms; leakage rate reported |
| Topic list | 10 sub-topics per label, generated once per (generator, label), cached |
| Parser | strip numbering, bullets, quotes, `<think>…</think>`, "Label:" prefixes; drop lines containing "here are"/"example"; length 4–80 words (AG) / 3–60 (SST-2); drop prompt echoes (8-gram overlap with prompt) |
| Near-dup | MiniLM cosine > 0.95, keep the earlier item |
| aug500 | word dropout p=0.1 then 1 random swap per copy |
| MiniLM+LR | `LogisticRegression(C=1.0, max_iter=2000)`; TF-IDF checker: unigrams+bigrams, C=10 |
| DistilBERT | dynamic padding; evaluate only at step 300; `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| Bootstrap | 1,000 paired resamples over test items per seed, then averaged |
| Q5 LLM classifier | "Answer with exactly one of: …"; first matching label word, case-insensitive; unparseable = wrong (rate reported); few-shot uses all of R if k=10, else 5 per class |
| Generators | slots fixed in `config.yaml` after Monday's `ollama pull` check and **before** any generation: G2 = `llama3.2:3b`; G1, G3 = two other available 3–4B models (e.g. `qwen2.5:3b`, `gemma3:4b`); checker_llm = a fourth model if available, else G1 (documented); `think=False` for thinking models |
| Ollama seed | stable hash of (config_id, call_idx) |
| Run id / layout | `{task}_{gen}_{method}_{cond}_{student}_s{seed}`; JSONL fields: text, label, gen, digest, method, prompt_id, seed, call_idx, raw_output_ref, timestamp |

## Amendment 1 (Mon Dec 7, 2026, 17:30 CST — before any experiment result existed)
Measured generation speed in the smoke test (~95 items/min) was much faster than estimated, so two generators were added to Q1:
- **G4 = `llama3.2:1b`** (same family as G2 `llama3.2:3b`, smaller)
- **G5 = `qwen2.5:7b`** (same family as G1 `qwen2.5:3b`, larger)

New exploratory hypothesis **H7**: within a model family, a larger generator does not necessarily produce more useful training data (AgoraBench found generator size / problem-solving ability does not predict data quality). Comparisons: G4 vs G2 (Llama 1B vs 3B), G1 vs G5 (Qwen 3B vs 7B), on `R+S` with the same student. This is exploratory: the size comparison is two pairs, not a scaling law.
Everything else is unchanged: G2 remains the pre-registered generator for Q2; the DistilBERT subset gains `R+S`, `R+S_filtered`, `R+S_randomdrop` for G4 and G5 (2 seeds), as for the other Q1 generators. `run.py generate` now pulls any missing model automatically and continues past a failed config.

## Amendment 2 (Mon Dec 7, 2026, 23:20 CST — AFTER the main results were seen; exploratory only)
The main results showed synthetic data helped on SST-2 but not on AG News, with the loss concentrated in Sci/Tech (Sci/Tech items misclassified as Business). A post-hoc check found the real AG News data is 2004 news (12.3% of test items mention 2004-era terms, 0.4% 2020s terms) while the synthetic news is modern (0.4–3.2% vs 5.8–20%). Because these analyses were designed after seeing results, they are reported separately in `results/exploratory.md` and are not used for the pre-registered conclusions.
- **E1 era-matched generation:** G2 and G5 regenerate AG News with the few-shot prompt plus one sentence ("Write them as news from around 2004, matching the time period of the examples"). Compared with the normal few-shot data on `R+S` and `R+S_filtered` (DistilBERT, 3 seeds; MiniLM), plus Sci/Tech recall and era-term rates.
- **E2 LLM few-shot baseline with num_ctx=8192:** the first few-shot LLM baseline collapsed onto a few labels; the AG News prompt (~1,700 words) may have exceeded Ollama's default context. Rerun with an explicit 8k context.
- **E3 / third seed / Q6:** the planned "could" items (second generation seed, DistilBERT seed 2, recursive-seeding drift) are run as well.
