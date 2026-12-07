"""The fixed student models that define the benchmark.

- MiniLM+LR: frozen sentence embeddings + logistic regression (seconds per run).
  LogisticRegression(lbfgs) is deterministic, so its training seed changes nothing;
  its variance comes from data subsampling instead (see train grid).
- DistilBERT: fine-tuned for EXACTLY `steps` optimizer steps in every condition.
- TF-IDF+LR: used only as the label-check filter (a different model family from both students).
"""
import math
import os
import random
from pathlib import Path

import numpy as np

from .data import n_classes


def minilm_lr(train_df, test_texts, embedder, seed=0):
    from sklearn.linear_model import LogisticRegression
    X = embedder.encode(train_df["text"].tolist())
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    clf.fit(X, train_df["label"].values)
    return clf.predict_proba(embedder.encode(list(test_texts)))


def tfidf_checker(train_df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                         LogisticRegression(C=10.0, max_iter=2000))
    pipe.fit(train_df["text"].tolist(), train_df["label"].values)
    return pipe


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _tiny_model_and_tokenizer(texts, C):
    """Offline-test stand-in: a tiny random DistilBERT with a word-level tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                     cls_token="[CLS]", sep_token="[SEP]")
    conf = DistilBertConfig(vocab_size=hf_tok.vocab_size, dim=64, hidden_dim=128, n_layers=2, n_heads=2,
                            num_labels=C, max_position_embeddings=128)
    return DistilBertForSequenceClassification(conf), hf_tok


def distilbert(train_df, test_texts, cfg, task, seed=0, log=None):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    dcfg = cfg["distilbert"]
    C = n_classes(task)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dcfg["model"] == "tiny-random":
        model, tok = _tiny_model_and_tokenizer(train_df["text"].tolist() + list(test_texts), C)
    else:
        local = Path(cfg["models_dir"]) / dcfg["model"]
        src = str(local) if local.exists() else dcfg["model"]
        tok = AutoTokenizer.from_pretrained(src)
        model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=C)
    dev = _device()
    model.to(dev)

    texts = train_df["text"].tolist()
    labels = train_df["label"].tolist()
    steps, bs = dcfg["steps"], dcfg["batch"]
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < steps * bs:  # cycle the training set as many epochs as needed
        order.extend(rng.permutation(len(texts)).tolist())
    opt = torch.optim.AdamW(model.parameters(), lr=dcfg["lr"])
    sched = get_linear_schedule_with_warmup(opt, int(dcfg["warmup"] * steps), steps)
    model.train()
    for step in range(steps):
        idx = order[step * bs:(step + 1) * bs]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=dcfg["max_len"], padding=True,
                  return_tensors="pt").to(dev)
        out = model(**enc, labels=torch.tensor([labels[i] for i in idx], device=dev))
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        if log and (step + 1) % 100 == 0:
            log(f"    step {step + 1}/{steps} loss {out.loss.item():.3f}")
    model.eval()
    probs = []
    test_texts = list(test_texts)
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            enc = tok(test_texts[i:i + 64], truncation=True, max_length=dcfg["max_len"], padding=True,
                      return_tensors="pt").to(dev)
            probs.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    epochs = steps * bs / max(1, len(texts))
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return np.concatenate(probs), {"epochs": round(epochs, 2), "device": dev}


def epochs_for(n, cfg):
    return math.ceil(cfg["distilbert"]["steps"] * cfg["distilbert"]["batch"] / max(1, n))
