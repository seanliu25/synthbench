"""LLM access: Ollama through LangChain, plus a deliberately messy mock for offline tests."""
import random
import re


class OllamaLLM:
    def __init__(self, model, cfg):
        from langchain_ollama import ChatOllama  # imported lazily so tests run without Ollama
        self._ChatOllama = ChatOllama
        self.model = model
        self.cfg = cfg
        self.think_off = any(model.startswith(p) for p in cfg.get("thinking_models", []))
        self._digest = None

    @property
    def digest(self):
        if self._digest is None:
            try:
                import ollama
                for m in ollama.list().models:
                    if m.model == self.model or m.model == self.model + ":latest":
                        self._digest = m.digest[:12]
                        break
            except Exception:
                pass
            self._digest = self._digest or "unknown"
        return self._digest

    def chat(self, system, user, seed, temperature, num_predict, top_p=0.95, num_ctx=None):
        kwargs = dict(model=self.model, temperature=temperature, top_p=top_p,
                      num_predict=num_predict, seed=int(seed))
        if num_ctx:
            kwargs["num_ctx"] = int(num_ctx)
        if self.think_off:
            kwargs["reasoning"] = False
        llm = self._ChatOllama(**kwargs)
        msgs = [("system", system), ("human", user)] if system else [("human", user)]
        return llm.invoke(msgs).content


# ---------------------------------------------------------------- mock
_AG_VOCAB = {
    0: ["prime minister", "parliament", "ceasefire", "embassy", "election", "refugees", "summit", "diplomats"],
    1: ["coach", "championship", "striker", "playoffs", "season opener", "quarterback", "goal", "tournament"],
    2: ["shares", "quarterly profit", "merger", "investors", "central bank", "retail sales", "stock market", "ceo"],
    3: ["software", "smartphone", "researchers", "satellite", "chipmaker", "internet", "spacecraft", "startup app"],
}
_SST_VOCAB = {
    0: ["dull", "tedious", "a mess", "lifeless", "painfully slow", "forgettable", "clumsy", "boring"],
    1: ["delightful", "moving", "a triumph", "sharp and funny", "beautifully acted", "gripping", "charming", "wonderful"],
}


class MockLLM:
    """Fake generator that imitates the ugly output of small models (preambles, numbering,
    quotes, label lines, think blocks, occasional wrong label and duplicates)."""

    model = "mock"
    digest = "mock000"

    def __init__(self, model="mock", cfg=None):
        self.model = f"mock-{model}"
        # different 'generators' get different noise levels so Q1 has something to compare
        self.noise = 0.05 + (sum(map(ord, model)) % 4) * 0.05

    def _label_from_prompt(self, user, task):
        m = re.search(r'category "([^"]+)"', user)
        name = m.group(1) if m else ""
        names = (["world news", "sports", "business", "science and technology"] if task == "ag_news"
                 else ["negative", "positive"])
        return names.index(name) if name in names else 0

    def chat(self, system, user, seed, temperature, num_predict, top_p=0.95, num_ctx=None):
        rng = random.Random(seed)
        if "Classify the text" in user:
            return self._classify(user, rng)
        if "sub-topics" in user:
            return "\n".join(f"{i+1}. subtopic {rng.randint(0, 999)}" for i in range(10))
        task = "sst2" if "movie review" in user else "ag_news"
        y = self._label_from_prompt(user, task)
        vocab = _AG_VOCAB if task == "ag_news" else _SST_VOCAB
        n = int(re.search(r"Write (\d+)", user).group(1)) if re.search(r"Write (\d+)", user) else 5
        lines = []
        if rng.random() < 0.5:
            lines.append(rng.choice(["Here are 5 examples:", "Sure! Here are the sentences:", "Okay."]))
        if rng.random() < 0.15:
            lines.insert(0, "<think>I should write varied lines.</think>")
        for i in range(n):
            yy = y if rng.random() > self.noise else rng.choice([c for c in vocab if c != y])
            words = rng.sample(vocab[yy], 2)
            if task == "ag_news":
                body = (f"Officials report the {words[0]} news as {words[1]} draws attention "
                        f"in report number {rng.randint(1, 10**6)} this week.")
            else:
                body = f"the film is {words[0]} and frankly {words[1]} from start to finish {rng.randint(1, 10**6)} ."
            style = rng.random()
            if style < 0.3:
                body = f"{i+1}. {body}"
            elif style < 0.45:
                body = f'- "{body}"'
            elif style < 0.55:
                body = f"{body} (Label: {yy})"
            lines.append(body)
            if rng.random() < 0.05:
                lines.append(body)  # duplicate
        if rng.random() < 0.3:
            lines.append("I hope these examples help!")
        return "\n".join(lines)

    def _classify(self, user, rng):
        cats = re.search(r"exactly one of: (.+?)\.\n", user).group(1).split(", ")
        text = user.rsplit("Text:", 1)[-1].lower()
        vocab = _AG_VOCAB if len(cats) == 4 else _SST_VOCAB
        for y, words in vocab.items():
            if any(w in text for w in words):
                return cats[y] if rng.random() > 0.1 else rng.choice(cats)
        return rng.choice(cats + ["I am not sure."])


def get_llm(model, cfg):
    if cfg.get("mock"):
        return MockLLM(model, cfg)
    return OllamaLLM(model, cfg)
