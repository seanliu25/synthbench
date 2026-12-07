# Plan review log (Dec 6, 2026)

The plan in PLAN.md went through four AI review passes before any code was written. This log records what each pass found and what changed. It is part of the "show your work" record.

## Pass 1 — Feasibility test (agent ran code in a cloud sandbox)
Measured / checked:
- All packages install; torch has macOS arm64 wheels for Python 3.15 (needs macOS ≥ 14) and 3.12.
- Hugging Face, ollama.com and the PyTorch index are blocked in the sandbox → models and data must be fetched on the Mac. GitHub CSV copies of AG News (120k/7.6k) and sentence-level SST-2 (6,920/872/1,821) download fine.
- DistilBERT: 2.7 s/step on a 2-core CPU (≈13.5 min per 300-step run); estimated 1–3 min on Apple Silicon MPS.
- Toy gap test (stand-in embeddings): AG News 25/class vs 2,000 gave only a 4.2-point gap with GloVe+LR — likely smaller with MiniLM → PGR could be noise.
- Arithmetic: run count was double-counted; total LLM calls ≈ 12.8k–17.6k as first planned.
Changes: k chosen by a pilot on a train-only validation split; data from GitHub CSVs; models downloaded first on Monday; run count corrected; thinking mode off for thinking models.

## Pass 2 — Logic review
Main findings: (1) "300 steps or 5 epochs, whichever is fewer" under-trained the small-R baseline and inflated PGR; (2) Q2 generator and DistilBERT subset were to be chosen by test score; (3) the label checker changed with the generator; (4) filtering confounded quality with quantity; (5) augmentation size unspecified; (6) Q2 methods differed in several factors; (7) generation variance ignored; (8) PGR unstable near chance; plus missing hypotheses, decision rule, failure analysis, scope.
Changes: exactly 300 steps for every condition; pre-registered generator/subset; one fixed checker; size-matched random-drop control; aug500; matched templates and round-robin seeds; hypotheses H1–H6; paired-bootstrap decision rule; PGR gate; failure analysis; scope statement.

## Pass 3 — Critical verification (agent re-checked pass 1 and pass 2 independently)
Verified: wheel tags, dataset row counts (hash-matched), toy-gap script has no leakage, run count.
Found wrong/inconsistent: generation time estimate (0.8–3.75 h, not 1.3–3.5 h); torch on macOS 13 needs 2.11.0; MiniLM checker + MiniLM student made Q3 self-confirming; 0.35 threshold was laxer than chance for 2 classes; random-drop not on the main student; pilot sets not specified as disjoint.
Changes: TF-IDF+LR checker (different model family); threshold 1/C; random-drop added to DistilBERT subset; second generation seed made a planned run; pilot sets disjoint from R, R_ref, test; fixed estimates.

## Pass 4 — Adversarial review (verdict: GO WITH CHANGES)
Top attacks: small-model output parsing is the single point of failure and a mock generator hides it; laptop sleep kills long runs; Ollama + MPS training compete for memory; leftover contradictions; too many pairwise tests; Streamlit couldn't honestly compute PGR for a real user; no "synthetic ≈ N real labels" measure; a citation error (arXiv 2310.07849 is Z. Li, Zhu, Lu & Yin — verified); encoder-decoders not actually used; AI-assistance disclosure needed.
Changes: robust parser with messy-output unit tests + Monday 50-item smoke test; caffeinate + resumable cache; DistilBERT after generation; six primary comparisons, rest exploratory; Streamlit = results browser + honest live demo; real-data equivalence curve; citation fixed; minimum viable result and must/should/could tiers; implementation defaults table; AI-assistance section in the report.
