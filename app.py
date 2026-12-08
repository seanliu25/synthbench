"""SynthBench Streamlit app.

Tab 1 - Results browser for the benchmark study (tables, figures, synthetic samples, data cards).
Tab 2 - Live demo on your own small labeled CSV: generate -> filter -> MiniLM+LR.
        A real user has no R_ref and no labeled test set, so the demo CANNOT compute PGR.
        It reports what can honestly be measured: leave-one-out accuracy on your own examples,
        diversity, and how much the filter removed.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sb.config import load_config
from sb.data import TASKS

st.set_page_config(page_title="SynthBench", layout="wide")
cfg = load_config()
RES = Path(cfg["results_dir"])
SYN = Path(cfg["cache_dir"]) / "synth"

st.title("SynthBench")
st.caption("When does LLM-generated training data help a small classifier? "
           "All synthetic text shown here is machine-generated and labeled as such.")
tab1, tab2 = st.tabs(["Benchmark results", "Try it on your data"])

# ---------------------------------------------------------------- tab 1
with tab1:
    if not (RES / "summary.csv").exists():
        st.info("No results yet. Run `python run.py analyze` first.")
    else:
        if cfg.get("mock"):
            st.error("MOCK MODE results: fake LLM output, not real findings.")
        st.subheader("Pre-registered comparisons (P1-P6)")
        st.markdown((RES / "primary.md").read_text())
        st.subheader("Figures")
        figs = sorted(RES.glob("*.png"))
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.name, width="stretch")
        st.subheader("Tables")
        for name in ["summary.csv", "pgr_and_deltas.csv", "real_label_equivalence.csv", "intrinsic.csv",
                     "filter_by_class.csv", "synth_subsample_spread.csv", "q6_drift.csv", "spearman_descriptive.csv"]:
            p = RES / name
            if p.exists():
                with st.expander(name):
                    st.dataframe(pd.read_csv(p), width="stretch")

    st.subheader("Synthetic sample viewer")
    cards = sorted(c for c in SYN.glob("*.card.json") if "smoke" not in c.name)
    if cards:
        cid = st.selectbox("Synthetic dataset", [c.name[:-10] for c in cards])
        card = json.load(open(SYN / f"{cid}.card.json"))
        raw = pd.read_json(SYN / f"{cid}.jsonl", lines=True)
        filt_p = SYN / f"{cid}.filtered.jsonl"
        kept = set(pd.read_json(filt_p, lines=True)["text"]) if filt_p.exists() else set()
        task = card["task"]
        raw["class"] = raw["label"].map(lambda y: TASKS[task]["labels"][y])
        raw["kept_by_filter"] = raw["text"].isin(kept) if kept else None
        c1, c2 = st.columns([2, 1])
        with c1:
            cls = st.multiselect("Classes", TASKS[task]["labels"], default=TASKS[task]["labels"])
            show = raw[raw["class"].isin(cls)].sample(min(25, len(raw)), random_state=0)
            st.dataframe(show[["class", "text", "kept_by_filter", "topic"]], width="stretch", height=500)
        with c2:
            st.markdown("**Data card**")
            st.json(card)
            rep = SYN / f"{cid}.filter_report.json"
            if rep.exists():
                st.markdown("**Filter report**")
                st.json(json.load(open(rep)))

# ---------------------------------------------------------------- tab 2
with tab2:
    st.markdown(
        "Upload a small CSV with columns `text` and `label` (10-50 examples per class). "
        "The app generates synthetic examples with a local Ollama model, filters them, and compares "
        "**leave-one-out accuracy on your own examples** with and without the synthetic data.\n\n"
        "**What this cannot tell you:** without a separate labeled test set it cannot compute PGR or "
        "promise real-world accuracy. Leave-one-out on a few dozen items is noisy; treat it as a first signal.")
    up = st.file_uploader("Labeled CSV", type="csv")
    task_desc = st.text_input("Task description", "classify customer support tickets by topic")
    item_desc = st.text_input("What one item looks like", "short customer support messages")
    model = st.text_input("Ollama model", cfg["generators"]["G2"])
    per_class = st.slider("Synthetic items per class", 10, 100, 30, step=10)
    if up is not None and st.button("Run"):
        from sb.embed import Embedder
        from sb.filters import filter_config
        from sb.generate import generate, load_synth
        from sb.metrics import diversity
        from sklearn.linear_model import LogisticRegression

        R = pd.read_csv(up)[["text", "label"]].dropna()
        names = sorted(R["label"].astype(str).unique())
        R["label"] = R["label"].astype(str).map(names.index)
        TASKS["custom"] = {"labels": names, "prompt_names": names, "task_desc": task_desc, "item_desc": item_desc,
                           "leak_words": [n.lower() for n in names], "min_words": 3, "max_words": 80}
        app_cfg = dict(cfg, generators={"APP": model}, n_synth=per_class * len(names))
        app_cfg["num_predict"] = dict(cfg["num_predict"], custom=400)
        app_cfg["cache_dir"] = str(Path(cfg["cache_dir"]) / "app")
        (Path(app_cfg["cache_dir"]) / "synth").mkdir(parents=True, exist_ok=True)
        emb = Embedder(app_cfg)
        tag = f"_{abs(hash(up.getvalue())) % 10**8}"
        with st.status("Generating...", expanded=True) as s:
            cid = generate(app_cfg, "custom", "APP", "fewshot", R, embedder=emb, tag=tag, log=st.write)
            rep = filter_config(app_cfg, "custom", cid, R, emb, log=st.write)
            s.update(label="Done", state="complete")
        S = load_synth(app_cfg, cid, "filtered")
        XR, yR = emb.encode(R["text"].tolist()), R["label"].values

        def loo(extra_X=None, extra_y=None):
            correct = []
            for i in range(len(R)):
                m = np.ones(len(R), bool)
                m[i] = False
                X, y = XR[m], yR[m]
                if extra_X is not None:
                    X, y = np.vstack([X, extra_X]), np.concatenate([y, extra_y])
                clf = LogisticRegression(max_iter=2000).fit(X, y)
                correct.append(clf.predict(XR[i:i + 1])[0] == yR[i])
            return float(np.mean(correct))

        a_r = loo()
        a_rs = loo(emb.encode(S["text"].tolist()), S["label"].values) if len(S) else float("nan")
        c1, c2, c3 = st.columns(3)
        c1.metric("LOO accuracy, your data only", f"{a_r:.1%}")
        c2.metric("LOO accuracy, + filtered synthetic", f"{a_rs:.1%}", f"{(a_rs - a_r) * 100:+.1f} pts")
        c3.metric("Filter kept", f"{rep['n_kept']}/{rep['n_raw']}")
        st.write(f"Diversity (1 - mean cosine): synthetic {diversity(emb.encode(S['text'].tolist())):.3f} "
                 f"vs your data {diversity(XR):.3f}")
        st.dataframe(pd.DataFrame(rep["per_class"]).T.rename(index=lambda y: names[int(y)]))
        S["class"] = S["label"].map(lambda y: names[y])
        st.dataframe(S[["class", "text"]], width="stretch")
        st.download_button("Download synthetic data (marked synthetic)",
                           S.assign(source="synthetic-LLM", generator=model)[["text", "class", "source", "generator"]]
                           .to_csv(index=False), file_name="synthetic_data.csv")
