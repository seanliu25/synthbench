"""Turns runs/ into results/: summary tables, the six pre-registered comparisons (P1-P6),
PGR, real-data equivalence, intrinsic data metrics, filter reports and figures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TASKS, leakage_rate, load_split, n_classes
from .generate import config_id, load_synth, synth_dir
from .metrics import (class_balance, distinct_n, diversity, ngram_overlap_rate, paired_diff, pgr,
                      seed_copying)

LABEL = {"R": "R only", "R_ref": "R_ref (2,000 real)", "R+aug500": "R + shuffle/dropout aug",
         "R+S": "R + synthetic", "R+S_filtered": "R + synthetic (filtered)",
         "R+S_randomdrop": "R + synthetic (random drop)", "S": "synthetic only"}


def load_runs(cfg):
    rows, preds = [], {}
    for p in Path(cfg["runs_dir"]).glob("*/metrics.json"):
        m = json.load(open(p))
        rows.append(m)
        preds[m["run_id"]] = np.load(p.parent / "preds.npy")
    return pd.DataFrame(rows), preds


def _p(df, preds, task, cond, cid, student):
    sel = df[(df.task == task) & (df.cond == cond) & (df.student == student)]
    sel = sel[sel.config_id.isna()] if cid is None else sel[sel.config_id == cid]
    sel = sel.sort_values("seed")
    return [preds[r] for r in sel.run_id], sel


def primary_student(df, task):
    return "distilbert" if ((df.task == task) & (df.student == "distilbert") & (df.cond == "R")).any() else "minilm"


def summary(df):
    g = df.groupby(["task", "config_id", "cond", "student"], dropna=False)
    s = g.agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), f1_mean=("macro_f1", "mean"),
              n_seeds=("seed", "nunique"), n_train=("n_train", "first")).reset_index()
    return s.sort_values(["task", "student", "config_id", "cond"], na_position="first")


def fmt_diff(d):
    sig = "**yes**" if d["significant"] else "no"
    return (f"{d['diff'] * 100:+.1f} pts [95% CI {d['ci_lo'] * 100:+.1f}, {d['ci_hi'] * 100:+.1f}]; "
            f"seed range {d['seed_min'] * 100:+.1f}..{d['seed_max'] * 100:+.1f}; detectable: {sig}")


def primary(cfg, df, preds):
    lines = ["# Pre-registered primary comparisons (P1-P6)", "",
             "Decision rule: a difference counts only if the 95% paired-bootstrap CI excludes 0. "
             "Everything not listed here is exploratory.", ""]
    for task in cfg["tasks"]:
        y = load_split(cfg, task, "test")["label"].values
        st = primary_student(df, task)
        lines += [f"## {task} (student: {st})", ""]
        g = {slot: config_id(cfg, task, slot, cfg["q1_method"]) for slot in cfg["generators"]}

        def P(cond, cid, student=st):
            return _p(df, preds, task, cond, cid, student)[0]

        def cmp(name, a, b):
            if a and b:
                lines.append(f"- {name}: {fmt_diff(paired_diff(a, b, y, cfg['bootstrap_resamples']))}")
            else:
                lines.append(f"- {name}: not available yet")

        base, ref = P("R", None), P("R_ref", None)
        # P1
        lines.append("**P1 (H1) generators, R+S:**")
        for slot, cid in g.items():
            a = P("R+S", cid)
            zs = df[(df.task == task) & (df.cond == "llm_zeroshot") & (df.slot == slot)]
            zs_acc = f"; generator zero-shot acc {zs.acc.iloc[0]:.3f}" if len(zs) else ""
            if a:
                pg = pgr(a, base, ref, y) if base and ref else {"pgr": None}
                pg_s = f"PGR {pg['pgr']:.0f}%" if pg.get("pgr") is not None else pg.get("note", "PGR n/a")
                lines.append(f"  - {slot} ({cfg['generators'][slot]}): acc {np.mean([(p == y).mean() for p in a]):.3f}; {pg_s}{zs_acc}")
        slots = list(g)
        for i in range(len(slots)):
            for j in range(i + 1, len(slots)):
                cmp(f"  {slots[i]} vs {slots[j]}", P("R+S", g[slots[i]]), P("R+S", g[slots[j]]))
        lines.append("**P2 (H2) few-shot vs zero-shot (G2, R+S):**")
        cmp("  fewshot - zeroshot", P("R+S", g["G2"]), P("R+S", config_id(cfg, task, "G2", "zeroshot")))
        lines.append("**P3 (H3) filtered vs size-matched random drop:**")
        for slot, cid in g.items():
            cmp(f"  {slot} filtered - randomdrop", P("R+S_filtered", cid), P("R+S_randomdrop", cid))
        lines.append("**P4 (H4) LLM synthetic vs shuffle/dropout augmentation (G2):**")
        cmp("  R+S - R+aug500", P("R+S", g["G2"]), P("R+aug500", None))
        lines.append("**P5 (H5) gain over R (G2 few-shot), compare across tasks:**")
        cmp(f"  {task}: R+S - R", P("R+S", g["G2"]), base)
        lines.append("**P6 (H6) student vs the generator itself (G2):**")
        a = P("R+S", g["G2"])
        for mode in ("zeroshot", "fewshot"):
            llm_runs = df[(df.task == task) & (df.cond == f"llm_{mode}") & (df.slot == "G2")]
            b = [preds[r] for r in llm_runs.run_id] if len(llm_runs) else []
            cmp(f"  student R+S - LLM {mode}", a, b)
        lines.append("")
    return "\n".join(lines)


def pgr_table(cfg, df, preds):
    rows = []
    for (task, cid, cond, student), _ in df[df.config_id.notna()].groupby(["task", "config_id", "cond", "student"]):
        if "#" in cond:
            continue
        y = load_split(cfg, task, "test")["label"].values
        c, _ = _p(df, preds, task, cond, cid, student)
        b, _ = _p(df, preds, task, "R", None, student)
        r, _ = _p(df, preds, task, "R_ref", None, student)
        if not (c and b and r):
            continue
        res = pgr(c, b, r, y)
        d = paired_diff(c, b, y)
        rows.append({"task": task, "config_id": cid, "cond": cond, "student": student,
                     "delta_acc_vs_R": d["diff"], "delta_ci_lo": d["ci_lo"], "delta_ci_hi": d["ci_hi"],
                     "pgr": res.get("pgr"), "pgr_ci_lo": res.get("ci_lo"), "pgr_ci_hi": res.get("ci_hi"),
                     "gap_R_to_Rref": res["gap"]})
    return pd.DataFrame(rows)


def subsample_spread(df):
    sub = df[df.cond.str.contains("#sub", regex=False)]
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby(["task", "config_id"]).acc.agg(["mean", "std", "min", "max"]).reset_index()


def real_equivalence(cfg, df):
    """'500 synthetic ~= N real labels' by interpolating the MiniLM real-data curve."""
    rows = []
    for task in cfg["tasks"]:
        C = n_classes(task)
        pts = []
        for _, r in df[(df.task == task) & (df.student == "minilm") & df.config_id.isna()].iterrows():
            if r.cond.startswith("curve_k"):
                pts.append((int(r.cond[7:]) * C, r.acc))
            elif r.cond == "R_ref":
                pts.append((cfg["ref_size"], r.acc))
            elif r.cond == "R":
                pts.append((r.n_train, r.acc))
        if len(pts) < 3:
            continue
        pts = sorted(pts)
        xs, ys = np.array([p[0] for p in pts]), np.maximum.accumulate(np.array([p[1] for p in pts]))
        for _, r in df[(df.task == task) & (df.student == "minilm") & (df.cond == "R+S")].iterrows():
            a = r.acc
            if a <= ys[0]:
                n_eq = f"<= {xs[0]}"
            elif a >= ys[-1]:
                n_eq = f">= {xs[-1]}"
            else:
                n_eq = f"~{int(np.interp(a, ys, xs))}"
            rows.append({"task": task, "config_id": r.config_id, "acc_R+S": a, "equivalent_real_labels": n_eq})
    return pd.DataFrame(rows), {t: None for t in cfg["tasks"]}


def intrinsic(cfg, df, embedder):
    rows = []
    for task in cfg["tasks"]:
        try:
            R = load_split(cfg, task, "R")
            test = load_split(cfg, task, "test")
            R_ref = load_split(cfg, task, "R_ref")
        except SystemExit:
            continue
        vr = embedder.encode(R["text"].tolist())
        from .students import minilm_lr
        for p in sorted(synth_dir(cfg).glob(f"{task}__*.card.json")):
            cid = p.name[: -len(".card.json")]
            if "smoke" in cid:
                continue
            S = load_synth(cfg, cid)
            if S is None or S.empty:
                continue
            vs = embedder.encode(S["text"].tolist())
            fid_probs = minilm_lr(R_ref, S["text"], embedder)  # analysis only: proxy, not ground truth
            rep_p = synth_dir(cfg) / f"{cid}.filter_report.json"
            rep = json.load(open(rep_p)) if rep_p.exists() else {}
            card = json.load(open(p))
            rows.append({
                "task": task, "config_id": cid, "n": len(S), "diversity": diversity(vs),
                "diversity_R": diversity(vr), "distinct2": distinct_n(S["text"]),
                "dup_rate": rep.get("dup_rate"), "label_check_removed": rep.get("label_check_rate"),
                "seed_copying": seed_copying(vs, vr), "test_8gram_overlap": ngram_overlap_rate(S["text"], test["text"]),
                "leakage_synth": leakage_rate(task, S["text"]), "leakage_R": leakage_rate(task, R["text"]),
                "label_fidelity_proxy": float((fid_probs.argmax(1) == S["label"].values).mean()),
                "class_balance": class_balance(S["label"], n_classes(task)),
                "parse_kept_frac": card["parse_stats"].get("kept", 0) / max(1, card["parse_stats"].get("lines", 1)),
                "calls": card["calls"], "shortfall": sum(card["shortfall"].values()) if card["shortfall"] else 0,
            })
    return pd.DataFrame(rows)


def filter_table(cfg):
    rows = []
    for p in sorted(synth_dir(cfg).glob("*.filter_report.json")):
        rep = json.load(open(p))
        for y, c in rep["per_class"].items():
            rows.append({"config_id": rep["config_id"], "class": y, **c})
    return pd.DataFrame(rows)


def figures(cfg, df, sm, eq, intr, pg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for task in cfg["tasks"]:
        st = primary_student(df, task)
        s = sm[(sm.task == task) & (sm.student == st) & ~sm.cond.str.contains("#")]
        if s.empty:
            continue
        s = s.copy()
        s["name"] = s.apply(lambda r: LABEL.get(r.cond, r.cond) + ("" if pd.isna(r.config_id) else
                                                                  f"\n{r.config_id.split('__', 1)[1]}"), axis=1)
        s = s.sort_values("acc_mean")
        fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(s))))
        ax.barh(s["name"], s["acc_mean"], xerr=s["acc_std"].fillna(0), color="#4C72B0")
        ax.set_xlim(max(0, s["acc_mean"].min() - 0.1), min(1, s["acc_mean"].max() + 0.05))
        ax.set_xlabel(f"test accuracy ({st})")
        ax.set_title(f"{task}: training-data conditions")
        ax.tick_params(axis="y", labelsize=6)
        fig.tight_layout()
        fig.savefig(out / f"conditions_{task}_{st}.png", dpi=150)
        plt.close(fig)
        # real-data curve
        cur = df[(df.task == task) & (df.student == "minilm") & df.config_id.isna() & df.cond.str.startswith("curve_k")]
        if len(cur):
            C = n_classes(task)
            cur = cur.assign(n=cur.cond.str[7:].astype(int) * C).sort_values("n")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(cur.n, cur.acc, "o-", label="real labels only")
            rs = df[(df.task == task) & (df.student == "minilm") & (df.cond == "R+S")]
            for _, r in rs.iterrows():
                ax.axhline(r.acc, ls="--", lw=0.8, alpha=0.6)
                ax.text(cur.n.max(), r.acc, r.config_id.split("__", 1)[1], fontsize=6, ha="right", va="bottom")
            ax.set_xscale("log")
            ax.set_xlabel("number of real labeled examples")
            ax.set_ylabel("test accuracy (MiniLM+LR)")
            ax.set_title(f"{task}: real-data curve vs R + synthetic (dashed)")
            fig.tight_layout()
            fig.savefig(out / f"real_curve_{task}.png", dpi=150)
            plt.close(fig)
    if len(intr) and len(pg):
        m = intr.merge(pg[(pg.cond == "R+S") & (pg.student == "minilm")], on=["task", "config_id"], how="inner")
        if len(m):
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
            for ax, col in zip(axes, ["diversity", "label_fidelity_proxy", "seed_copying"]):
                for task, g in m.groupby("task"):
                    ax.scatter(g[col], g["delta_acc_vs_R"] * 100, label=task)
                ax.set_xlabel(col)
                ax.set_ylabel("Δ acc vs R (pts)")
            axes[0].legend()
            fig.tight_layout()
            fig.savefig(out / "intrinsic_vs_gain.png", dpi=150)
            plt.close(fig)


def spearman(intr, pg):
    from scipy.stats import spearmanr
    out = []
    m = intr.merge(pg[(pg.cond == "R+S") & (pg.student == "minilm")], on=["task", "config_id"])
    for task, g in m.groupby("task"):
        for col in ["diversity", "distinct2", "label_fidelity_proxy", "seed_copying", "label_check_removed"]:
            if g[col].notna().sum() >= 4:
                rho, _ = spearmanr(g[col], g["delta_acc_vs_R"])
                out.append({"task": task, "metric": col, "spearman_rho": rho, "n_points": len(g),
                            "note": "descriptive only"})
    return pd.DataFrame(out)


def run(cfg, embedder, log=print):
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df, preds = load_runs(cfg)
    if df.empty:
        log("no runs yet")
        return
    if "config_id" not in df:
        df["config_id"] = None
    df["config_id"] = df["config_id"].where(df["config_id"].notna(), None)
    if "slot" not in df:
        df["slot"] = None
    sm = summary(df)
    sm.to_csv(out / "summary.csv", index=False)
    pg = pgr_table(cfg, df, preds)
    pg.to_csv(out / "pgr_and_deltas.csv", index=False)
    subsample_spread(df).to_csv(out / "synth_subsample_spread.csv", index=False)
    eq, _ = real_equivalence(cfg, df)
    eq.to_csv(out / "real_label_equivalence.csv", index=False)
    intr = intrinsic(cfg, df, embedder)
    intr.to_csv(out / "intrinsic.csv", index=False)
    filter_table(cfg).to_csv(out / "filter_by_class.csv", index=False)
    if len(intr) and len(pg):
        spearman(intr, pg).to_csv(out / "spearman_descriptive.csv", index=False)
    if len(intr):
        q6 = intr[intr.config_id.str.contains("_q6")].copy()
        if len(q6):
            q6["chain"] = q6.config_id.str.extract(r"_q6([AB])_")[0].map(
                {"A": "recursive (seeds from previous round)", "B": "control (seeds from R)"})
            q6["round"] = q6.config_id.str.extract(r"_r(\d)")[0].astype(int)
            accs = df[(df.student == "minilm") & (df.cond == "R+S")].set_index("config_id").acc
            q6["acc_R+S_minilm"] = q6.config_id.map(accs)
            q6[["chain", "round", "diversity", "distinct2", "seed_copying", "label_fidelity_proxy",
                "acc_R+S_minilm"]].sort_values(["chain", "round"]).to_csv(out / "q6_drift.csv", index=False)
    (out / "primary.md").write_text(primary(cfg, df, preds))
    figures(cfg, df, sm, eq, intr, pg, out)
    seeds_at_chance = df[(df.student == "distilbert") & (df.acc <= 1.0 / df.task.map(n_classes) + 0.02)]
    if len(seeds_at_chance):
        seeds_at_chance[["run_id", "acc"]].to_csv(out / "FLAG_seeds_at_chance.csv", index=False)
        log(f"WARNING: {len(seeds_at_chance)} DistilBERT runs ended near chance (see FLAG_seeds_at_chance.csv)")
    log(f"wrote results to {out}")
