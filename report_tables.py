"""Ablation tables for the report, one set per problem, as mean ± std across seeds.

Reads the compiled per-seed files written by group_results.py
(results_by_problem/<problem>/<problem>_seed<N>_results.json) and writes every table as
.csv, .md, .tex (booktabs) and .png into report_tables/, plus all_tables.md / all_tables.csv.

How a cell is computed
  1. For each seed, the metric is averaged over the cities (or city pairs) of that problem.
  2. The cell is the mean ± std of those per-seed averages (sample std, ddof=1); n = seeds.
  3. Where a method is stacked on several base models (Problem 3 reduction + NB/KNN/RF/MLP,
     Problem 4 semi-supervised wrappers + base classifiers, the "raw features" baselines), the
     cell uses the best base model for that method and column, picked by its mean over seeds.
     The chosen model is shown next to the value, e.g. "0.912 ± 0.004 (RF)".
  4. The best value in each column is bold. Reference rows (an upper bound such as fully
     supervised training) are shown in italics and are not candidates for bold.

Tables
  Problem 1           one table, sections Sky Condition (1.1) / Output Power (1.2),
                      models x {balanced accuracy, macro F1}
  Problem 1 (RF)      Random Forest per-class precision / recall / F1 / support, sections Sky Condition /
                      Output Power, as a table plus a bar chart (P1_random-forest_per-class_bars.png),
                      and the RF confusion matrices summed over all cities and seeds, row-normalized
                      (P1_random-forest_confusion.png / .csv; needs results saved with the counts)
  3-yr vs 6-yr        best model of Problems 1-4 on each 3-year dataset vs. its 6-year counterpart
                      (Davis, Huron, La Jolla, Santa Barbara); the mean 6-yr − 3-yr difference is
                      a separate narrow table with the same rows
  Problem 2           one table, sections same-city (2.1) / cross-city (2.2) / sequence (2.3),
                      models x {RMSE, nRMSE, MAE}; bold = best within each section
  Problem 3.1 / 3.2   {raw features baseline, PCA, KPCA, AE, VAE} x d, one table per metric, in
                      sections: 3.1 Sky Condition / Output Power; 3.2 Same-city / Cross-city /
                      Sequence (as in Problem 2); plus one table for each of how much the reduction
                      keeps: explained-variance ratio for PCA/KPCA, reconstruction MSE for AE/VAE
  Problem 4.1 / 4.2   {fully supervised reference, labeled-only baselines, self-training, label
                      spreading, label spreading + base classifier, co-training} x p
  Problem 4 extras    gain over supervised-only per labeled fraction (balanced accuracy, macro F1),
                      macro-F1 label-efficiency curves (P4_label-efficiency_macro-f1.png) and their AUC
  Problem 5 gain      transfer gain per k for 5.1 and 5.2: method − target-only few-shot baseline
  Problem 5.1 / 5.2   {in-domain reference, zero-shot and few-shot baselines, recalibration,
                      prediction as feature, fine-tuning} x k

Before building the tables, the script checks that results_by_problem/ is up to date: if any
file in results/ is newer than the compiled files (for example after rerunning one seed or one
problem), it reruns group_results.py first. Pass --no-regroup to skip this.

Usage:
    python report_tables.py --clean
    python report_tables.py --src results_by_problem --dst report_tables --ddof 1 --no-png --no-regroup
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

HIGHER_BETTER = {"balanced accuracy": True, "macro f1": True, "rmse": False, "normalized rmse": False,
                 "mean absolute error": False, "reconstruction mse": False, "explained variance": True}
METRICS = tuple(HIGHER_BETTER)
LABELS = {"balanced accuracy": "Balanced accuracy", "macro f1": "Macro F1", "rmse": "RMSE",
          "normalized rmse": "nRMSE", "mean absolute error": "MAE", "reconstruction mse": "Reconstruction MSE",
          "explained variance": "Explained-variance ratio", "precision": "Precision", "recall": "Recall",
          "f1-score": "F1", "support": "Test samples per city"}
DECIMALS = {"rmse": 2, "mean absolute error": 2, "reconstruction mse": 4, "support": 0}
METHODS = ["PCA", "KPCA", "AE", "VAE"]
METHOD_ALIASES = {"Autoencoder": "AE"}
DDOF = 1


# ----------------------------------------------------------------------------- loading
def load_seeds(src, pid):
    """{seed: compiled 'results'} for one problem."""
    out = {}
    for path in glob.glob(os.path.join(src, pid, f"{pid}_seed*_results.json")):
        seed = int(re.search(r"_seed(\d+)_results\.json$", path).group(1))
        with open(path, encoding="utf-8") as f:
            out[seed] = json.load(f)["results"]
    return out


def flatten(node, path, ctx, out):
    """One record per dict that has a 'model' (its metrics), or a 'Reconstruction MSE' / 'Explained
    Variance Ratio' (model None; the ratio list is summed into the cumulative explained variance).
    path = the dict keys leading there (list positions and 'results' wrappers left out);
    the city comes from the nearest dict above that names one."""
    if isinstance(node, dict):
        ctx = dict(ctx)
        if isinstance(node.get("training city"), str) and isinstance(node.get("target city"), str):
            ctx["city"] = f"{node['training city']}->{node['target city']}"
        elif isinstance(node.get("city"), str):
            ctx["city"] = node["city"]
        evr = node.get("Explained Variance Ratio")
        if isinstance(node.get("Reconstruction MSE"), (int, float)) or isinstance(evr, list):
            rec = {**ctx, "path": tuple(path), "model": None}
            if isinstance(node.get("Reconstruction MSE"), (int, float)):
                rec["reconstruction mse"] = node["Reconstruction MSE"]
            if isinstance(evr, list) and evr:
                rec["explained variance"] = float(sum(evr))     # cumulative ratio of the d components
            out.append(rec)
        if isinstance(node.get("model"), str):
            rec = {**ctx, "path": tuple(path), "model": node["model"]}
            for k in METRICS:
                if isinstance(node.get(k), (int, float)):
                    rec[k] = node[k]
            report = node.get("class report")
            if "macro f1" not in rec and isinstance(report, dict) and isinstance(report.get("macro avg"), dict):
                rec["macro f1"] = report["macro avg"].get("f1-score")
            out.append(rec)
        for k, v in node.items():
            if isinstance(v, (dict, list)) and k != "class report":
                flatten(v, path if k == "results" else path + [k], ctx, out)
    elif isinstance(node, list):
        for item in node:
            flatten(item, path, ctx, out)


def records(src, pid):
    rows = []
    for seed, results in load_seeds(src, pid).items():
        recs = []
        flatten(results, [], {}, recs)
        rows += [{**r, "seed": seed} for r in recs]
    df = pd.DataFrame(rows)
    for col in ("city", "model", "path") + METRICS:
        if col not in df:
            df[col] = None
    return df


def problem5_records(src, pid):
    """Problem 5 stores transfer results as 'mean balanced accuracy' per k, not as model dicts."""
    rows = []
    for seed, results in load_seeds(src, pid).items():
        for city, r in results.items():
            base = {"seed": seed, "city": city}
            for m in r.get("zero shot results", []):
                rows.append({**base, "group": "zero-shot", "model": m["model"], "k": None,
                             "balanced accuracy": m["balanced accuracy"]})
            torch = r.get("Pytorch MLP zero shot")
            if isinstance(torch, dict):
                rows.append({**base, "group": "zero-shot torch", "model": torch["model"], "k": None,
                             "balanced accuracy": torch["balanced accuracy"]})
            for t in r.get("transfer learning results", []):
                for name, res in t.items():
                    if not isinstance(res, dict):
                        continue
                    if name.startswith("Few-shot"):
                        for model in ("RF", "MLP"):
                            v = res.get(f"mean balanced accuracy {model}")
                            if v is not None:
                                rows.append({**base, "group": f"few-shot {model}", "model": model,
                                             "k": t["k"], "balanced accuracy": v})
                    elif "mean balanced accuracy" in res:
                        rows.append({**base, "group": name.replace(" Results", ""), "model": None,
                                     "k": t["k"], "balanced accuracy": res["mean balanced accuracy"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- statistics
def short_model(name):
    if name is None:
        return None
    for pattern, short in (("Naive Bayes", "NB"), ("NB", "NB"), ("KNN", "KNN"), ("Random Forest", "RF"),
                           ("RF", "RF"), ("Linear Regression", "LR"), ("Perceptron", "MLP"), ("MLP", "MLP")):
        if pattern in name:
            return short
    return name


def stats(d, metric):
    """Mean ± std over seeds of the per-seed average over cities."""
    if d is None or d.empty or metric not in d:
        return None
    d = d.dropna(subset=[metric])
    if d.empty:
        return None
    per_seed = d.groupby("seed")[metric].mean()
    std = float(per_seed.std(ddof=DDOF)) if len(per_seed) > DDOF else float("nan")
    return {"mean": float(per_seed.mean()), "std": std, "n": int(len(per_seed)), "model": None}


def best(d, metric, show_model=True):
    """Stats of the best base model in d (by mean over seeds)."""
    if d is None or d.empty or metric not in d:
        return None
    cells = []
    for model in d["model"].dropna().unique():
        c = stats(d[d["model"] == model], metric)
        if c:
            c["model"] = short_model(model) if show_model else None
            cells.append(c)
    if not cells:
        return None
    pick = max if HIGHER_BETTER[metric] else min
    return pick(cells, key=lambda c: c["mean"])


# ----------------------------------------------------------------------------- tables
class Table:
    def __init__(self, name, title, first_col, columns, bold=True):
        self.name, self.title, self.first_col, self.bold = name, title, first_col, bold
        self.bold_cells = None            # set of (row index, column label) to bold instead of the per-column best
        self.columns = columns            # [(label, metric)]
        self.rows = []                    # [(label, kind, {column label: cell})], kind: reference/baseline/method/group
        self.row_metrics = {}             # row index -> metric, for rows whose metric differs from the column's

    def add(self, label, kind, cells, metric=None):
        if metric:
            self.row_metrics[len(self.rows)] = metric
        self.rows.append((label, kind, cells))

    def metric_for(self, i, column_metric):
        return self.row_metrics.get(i, column_metric)

    def add_group(self, label):
        """Section header row. Bold best values are picked within each section."""
        self.rows.append((label, "group", {}))

    def group_of(self, i):
        for j in range(i, -1, -1):
            if self.rows[j][1] == "group":
                return self.rows[j][0]
        return None

    def best_in_column(self, col, metric, group=None):
        """Row indices of the best value in a column within one section: one per metric, so rows
        with different metrics (e.g. explained variance vs. reconstruction MSE) are compared apart."""
        by_metric = {}
        for i, r in enumerate(self.rows):
            c = r[2].get(col)
            if r[1] not in ("reference", "group") and self.group_of(i) == group and c:
                by_metric.setdefault(self.metric_for(i, metric), []).append((i, c["mean"]))
        return [(max if HIGHER_BETTER[m] else min)(vals, key=lambda iv: iv[1])[0] for m, vals in by_metric.items()]

    def bold_map(self):
        if self.bold_cells is not None:
            return set(self.bold_cells)
        if not self.bold:
            return set()
        groups = {self.group_of(i) for i in range(len(self.rows))}
        return {(i, col) for col, m in self.columns for g in groups for i in self.best_in_column(col, m, g)}


def fmt(cell, metric, with_model=True, pm="±"):
    if not cell:
        return "n/a"
    dec = DECIMALS.get(metric, 3)
    std = "–" if math.isnan(cell["std"]) else f"{cell['std']:.{dec}f}"
    sign = "+" if cell.get("signed") else ""
    text = f"{cell['mean']:{sign}.{dec}f} {pm} {std}"
    if cell["n"] < MAX_SEEDS:
        text += f" [n={cell['n']}]"
    if with_model and cell.get("model"):
        text += f" ({cell['model']})"
    return text


def write_table(t, dst, png):
    os.makedirs(dst, exist_ok=True)
    bold = t.bold_map()
    base = os.path.join(dst, t.name)

    # CSV, long format
    rows = []
    for i, (label, kind, cells) in enumerate(t.rows):
        if kind == "group":
            continue
        for col, metric in t.columns:
            c = cells.get(col)
            metric = t.metric_for(i, metric)
            rows.append({"table": t.name, "section": t.group_of(i), "row": label, "row kind": kind, "column": col, "metric": metric,
                         "base model": c.get("model") if c else None,
                         "mean": c["mean"] if c else None, "std": c["std"] if c else None,
                         "n": c["n"] if c else None, "mean ± std": fmt(c, metric, False),
                         "best in column": (i, col) in bold})
    pd.DataFrame(rows).to_csv(base + ".csv", index=False, encoding="utf-8-sig")

    # Markdown
    md = [f"**{t.title}**", "", "| " + " | ".join([t.first_col] + [c for c, _ in t.columns]) + " |",
          "|" + "---|" * (len(t.columns) + 1)]
    for i, (label, kind, cells) in enumerate(t.rows):
        if kind == "group":
            md.append(f"| **{label}** |" + " |" * len(t.columns))
            continue
        out = [f"*{label}*" if kind == "reference" else label]
        for col, metric in t.columns:
            text = fmt(cells.get(col), t.metric_for(i, metric))
            out.append(f"**{text}**" if (i, col) in bold else (f"*{text}*" if kind == "reference" else text))
        md.append("| " + " | ".join(out) + " |")
    md_text = "\n".join(md) + "\n"
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(md_text)

    # LaTeX (needs \usepackage{booktabs})
    def tex_escape(s):
        return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#").replace("−", "$-$")
    tex = [r"\begin{table}[ht]", r"\centering", r"\small",
           r"\caption{" + tex_escape(t.title) + "}", r"\label{tab:" + t.name + "}",
           *([r"\resizebox{\textwidth}{!}{%"] if len(t.columns) > 6 else []),
           r"\begin{tabular}{l" + "c" * len(t.columns) + "}", r"\toprule",
           " & ".join([tex_escape(t.first_col)] + [tex_escape(c) for c, _ in t.columns]) + r" \\", r"\midrule"]
    prev_kind = None
    for i, (label, kind, cells) in enumerate(t.rows):
        if kind == "group":
            if prev_kind is not None:
                tex.append(r"\midrule")
            tex.append(r"\multicolumn{" + str(len(t.columns) + 1) + r"}{l}{\textbf{" + tex_escape(label) + r"}} \\")
            prev_kind = kind
            continue
        if prev_kind not in (None, "group") and kind != prev_kind:
            tex.append(r"\midrule")
        prev_kind = kind
        out = [r"\textit{" + tex_escape(label) + "}" if kind == "reference" else tex_escape(label)]
        for col, metric in t.columns:
            c = cells.get(col)
            if not c:
                out.append("n/a")
                continue
            value = fmt({**c, "model": None}, t.metric_for(i, metric), pm=r"$\pm$").replace("–", "--")
            value = re.sub(r" \[n=(\d+)\]", r"$^{n=\1}$", value)
            if (i, col) in bold:
                value = r"\textbf{" + value + "}"
            elif kind == "reference":
                value = r"\textit{" + value + "}"
            if c.get("model"):
                value += r" {\scriptsize(" + tex_escape(c["model"]) + ")}"
            out.append(value)
        tex.append(" & ".join(out) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"] + (["}"] if len(t.columns) > 6 else []) + [r"\end{table}"]
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")

    if png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cell_text = [[label] + ([""] * len(t.columns) if kind == "group" else
                               [fmt(cells.get(col), t.metric_for(i, m)) for col, m in t.columns])
                     for i, (label, kind, cells) in enumerate(t.rows)]
        header = [t.first_col] + [c for c, _ in t.columns]
        width = 2.6 + 2.3 * len(t.columns)
        fig, ax = plt.subplots(figsize=(width, 0.4 + 0.3 * (len(t.rows) + 1)))
        ax.axis("off")
        tbl = ax.table(cellText=cell_text, colLabels=header, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.auto_set_column_width(col=list(range(len(header))))   # fit long row labels
        tbl.scale(1, 1.35)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if r == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#eeeeee")
            elif c == 0:
                cell.set_text_props(ha="left")
            if r > 0:
                kind = t.rows[r - 1][1]
                if kind == "group":
                    cell.set_facecolor("#e4ecf5")
                    cell.set_text_props(weight="bold")
                elif kind == "reference":
                    cell.set_text_props(style="italic")
                    cell.set_facecolor("#f7f7f7")
                if c > 0 and (r - 1, t.columns[c - 1][0]) in bold:
                    cell.set_text_props(weight="bold")
        import textwrap
        longest = max(len(str(x)) for row in cell_text + [header] for x in row)
        wrap_at = max(60, int(longest * 0.8 + 22 * len(t.columns)))   # roughly the table's width in characters
        ax.set_title(textwrap.fill(t.title, wrap_at), fontsize=10, pad=6)
        fig.tight_layout()
        fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return md_text, rows


# ----------------------------------------------------------------------------- problem builders
PROBLEM1 = [("1.1", "Sky Condition"), ("1.2", "Output Power")]


def tables_problem1(src):
    """One table for Problem 1, in sections by target (sky condition / output power)."""
    cols = [(LABELS[m], m) for m in ("balanced accuracy", "macro f1")]
    t = Table("P1_models", "Problem 1: supervised classification, mean over 9 cities", "Model", cols)
    for pid, label in PROBLEM1:
        df = records(src, pid)
        if df.empty:
            continue
        t.add_group(label)
        for model in df["model"].dropna().unique():
            d = df[df["model"] == model]
            t.add(model, "method", {c: stats(d, m) for c, m in cols})
    return [t]


CLASS_ORDER = ["Clear", "Partly-Cloudy", "Cloudy", "Low", "Medium", "High"]   # natural order in plots
PER_CLASS_MODEL = "Random Forest"


def per_class_records(src, pid, model=PER_CLASS_MODEL):
    """One row per (seed, city, class) from one model's class report."""
    rows = []
    for seed, results in load_seeds(src, pid).items():
        for city in results.get("results", []):
            for m in city.get("results", []):
                report = m.get("class report")
                if m.get("model") != model or not isinstance(report, dict):
                    continue
                for cls, vals in report.items():
                    if isinstance(vals, dict) and cls not in ("macro avg", "weighted avg"):
                        rows.append({"seed": seed, "city": city["city"], "model": model, "class": cls,
                                     **{k: vals.get(k) for k in ("precision", "recall", "f1-score", "support")}})
    df = pd.DataFrame(rows)
    if not df.empty:
        order = {c: i for i, c in enumerate(CLASS_ORDER)}
        df["order"] = df["class"].map(lambda c: order.get(c, len(order)))
    return df


def tables_problem1_per_class(src):
    """Per-class precision / recall / F1 of the Random Forest (the best Problem 1 model), mean over
    the 9 cities, mean ± std over seeds. No bold: the rows are classes, not competing methods."""
    metrics = ("precision", "recall", "f1-score", "support")
    cols = [(LABELS[m], m) for m in metrics]
    t = Table("P1_random-forest_per-class", f"Problem 1: per-class metrics of the {PER_CLASS_MODEL} "
              f"classifier, mean over 9 cities", "Class", cols, bold=False)
    for pid, label in PROBLEM1:
        df = per_class_records(src, pid)
        if df.empty:
            continue
        t.add_group(label)
        for cls in df.sort_values("order")["class"].unique():
            d = df[df["class"] == cls]
            t.add(cls, "method", {c: stats(d, m) for c, m in cols})
    return [t] if t.rows else []


def figure_problem1_per_class(src, dst):
    """Grouped bars of the Random Forest's per-class precision / recall / F1, one panel per task.
    Bar = mean over cities and seeds; error bar = std across the 9 cities (seed-averaged), which
    shows how much the class varies between datasets; dots = the individual cities."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(label, per_class_records(src, pid)) for pid, label in PROBLEM1]
    panels = [(label, df) for label, df in panels if not df.empty]
    if not panels:
        return None
    metrics = [("precision", "Precision", "#4C72B0"), ("recall", "Recall", "#DD8452"), ("f1-score", "F1", "#55A868")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.26
    for ax, (label, df) in zip(axes, panels):
        classes = list(df.sort_values("order")["class"].unique())
        x = np.arange(len(classes))
        per_city = df.groupby(["class", "city"])[[m for m, _, _ in metrics]].mean()     # average over seeds
        for j, (m, name, color) in enumerate(metrics):
            vals = [per_city.loc[c, m] for c in classes]
            means = [v.mean() for v in vals]
            stds = [v.std(ddof=1) for v in vals]
            pos = x + (j - 1) * width
            ax.bar(pos, means, width, yerr=stds, capsize=3, color=color, label=name, edgecolor="white", zorder=2)
            for p, v in zip(pos, vals):
                ax.scatter(np.full(len(v), p), v, s=7, color="black", alpha=0.45, zorder=3, linewidths=0)
            for p, mu in zip(pos, means):
                ax.text(p, 0.02, f"{mu:.2f}", ha="center", va="bottom", fontsize=7, color="white",
                        rotation=90, zorder=4)
        support = df.groupby("class")["support"].mean()
        ax.set_xticks(x, [f"{c}\n(n≈{support[c]:.0f} per city)" for c in classes])
        ax.set_title(label)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(metrics), fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.06))        # below the panels, so it never covers a bar
    fig.suptitle(f"Problem 1: {PER_CLASS_MODEL} per-class metrics across all 9 datasets\n"
                 "bars = mean over cities and seeds, error bars = std across cities, dots = individual cities",
                 fontsize=10)
    fig.tight_layout()
    os.makedirs(dst, exist_ok=True)
    path = os.path.join(dst, "P1_random-forest_per-class_bars.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def summed_confusion(src, pid, model=PER_CLASS_MODEL):
    """Sum one model's confusion-matrix counts over every city and seed of a problem.
    Returns (labels in CLASS_ORDER, counts array, number of matrices summed, number skipped).
    Result files written before the counts were saved only hold the PNG path; those are skipped."""
    total, labels, used, skipped = None, None, 0, 0
    for seed, results in load_seeds(src, pid).items():
        for city in results.get("results", []):
            for m in city.get("results", []):
                if m.get("model") != model:
                    continue
                cm = m.get("confusion matrix")
                if not (isinstance(cm, dict) and "counts" in cm):
                    skipped += 1
                    continue
                order = {c: i for i, c in enumerate(CLASS_ORDER)}
                these = sorted(cm["labels"], key=lambda c: order.get(c, len(order)))
                idx = [cm["labels"].index(c) for c in these]
                counts = np.asarray(cm["counts"], dtype=float)[np.ix_(idx, idx)]
                if labels is None:
                    labels, total = these, np.zeros_like(counts)
                if these != labels:
                    raise ValueError(f"{pid}: class labels differ between results ({these} vs {labels})")
                total += counts
                used += 1
    return labels, total, used, skipped


def figure_problem1_confusion(src, dst, model=PER_CLASS_MODEL):
    """Random Forest confusion matrices summed over all 9 cities and all seeds, one panel per task,
    row-normalized: each row is a true class and shows where its test samples were predicted (%).
    Also writes the summed counts and the row percentages to a CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels, rows = [], []
    for pid, label in PROBLEM1:
        labels, total, used, skipped = summed_confusion(src, pid, model)
        if skipped:
            print(f"   {pid}: {skipped} {model} result(s) have no confusion-matrix counts "
                  f"(written before the counts were saved); rerun problem{pid.replace('.', '_')} to include them")
        if not used:
            continue
        pct = 100 * total / total.sum(axis=1, keepdims=True)
        panels.append((pid, label, labels, total, pct, used))
        for i, true in enumerate(labels):
            for j, pred in enumerate(labels):
                rows.append({"problem": pid, "task": label, "model": model, "true class": true,
                             "predicted class": pred, "count": int(total[i, j]), "row %": pct[i, j],
                             "matrices summed": used})
    if not panels:
        return None
    os.makedirs(dst, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(dst, "P1_random-forest_confusion.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (pid, label, labels, total, pct, used) in zip(axes, panels):
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{pct[i, j]:.1f}%\n({int(total[i, j]):,})", ha="center", va="center", fontsize=9,
                        color="white" if pct[i, j] > 60 else "black")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{label}")
    fig.suptitle(f"Problem 1: {model} confusion matrices summed over all cities and seeds\n"
                 f"row-normalized (% of each true class), counts in parentheses", fontsize=10)
    fig.tight_layout()
    path = os.path.join(dst, "P1_random-forest_confusion.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def tables_problem2(src):
    """One table for all of Problem 2, in sections by setting. Bold = best within each section,
    since the sections average over different cities and are not directly comparable."""
    cols = [(LABELS[m], m) for m in ("rmse", "normalized rmse", "mean absolute error")]
    sections = [("2.1", "Same-city"), ("2.2", "Cross-city"), ("2.3", "Sequence")]
    t = Table("P2_models", "Problem 2: output-power regression. Same-city and sequence: mean over 9 cities; "
              "cross-city: trained on Davis6, mean over 3 target cities", "Model", cols)
    for pid, label in sections:
        df = records(src, pid)
        if df.empty:
            continue
        t.add_group(f"{label}")
        for model in df["model"].dropna().unique():
            d = df[df["model"] == model]
            t.add(model, "method", {c: stats(d, m) for c, m in cols})
    return [t]


PROBLEM3 = {  # table: (title, [(pid, baseline problem, section label)], metrics)
    "3.1": ("classification after dimension reduction, mean over 9 cities",
            [("3.1.1", "1.1", "Sky Condition"), ("3.1.2", "1.2", "Output Power")],
            ("balanced accuracy",)),
    "3.2": ("output-power regression after dimension reduction. Same-city and sequence: mean over 9 cities; "
            "cross-city: trained on Davis6, mean over 3 target cities",
            [("3.2.1", "2.1", "Same-city"), ("3.2.2", "2.2", "Cross-city"), ("3.2.3", "2.3", "Sequence")],
            ("normalized rmse",)),
}


QUALITY_METRIC = {"PCA": "explained variance", "KPCA": "explained variance",
                  "AE": "reconstruction mse", "VAE": "reconstruction mse"}
QUALITY_LABEL = {"explained variance": "explained variance", "reconstruction mse": "reconstruction MSE"}


def problem3_records(src, pid):
    df = records(src, pid)
    if df.empty:
        return df
    df["method"] = df["path"].map(lambda p: METHOD_ALIASES.get(p[0], p[0]) if p else None)
    df["d"] = df["path"].map(lambda p: int(p[1][1:]) if p and len(p) > 1 and p[1][1:].isdigit() else None)
    return df


def tables_problem3(src):
    """One table per metric for 3.1 and for 3.2, in sections like Problems 1 and 2, plus one
    reconstruction-MSE table for each. Bold = best within each section."""
    out = []
    for table_id, (title, parts, metrics) in PROBLEM3.items():
        data = [(pid, base_pid, label, problem3_records(src, pid)) for pid, base_pid, label in parts]
        data = [x for x in data if not x[3].empty]
        if not data:
            continue
        ds = sorted({int(d) for *_, df in data for d in df["d"].dropna().unique()})
        for metric in metrics:
            cols = [(f"d = {d}", metric) for d in ds]
            t = Table(f"P{table_id}_{metric.replace(' ', '-')}",
                      f"Problem {table_id}: {title}. {LABELS[metric]}, best base model per method and d",
                      "Features", cols)
            for pid, base_pid, label, df in data:
                t.add_group(label)
                b = best(records(src, base_pid), metric)
                t.add(f"Raw features, no reduction (Problem {base_pid})", "baseline", {c: b for c, _ in cols})
                models = df[df["model"].notna()]
                for method in METHODS:
                    t.add(method, "method", {f"d = {d}": best(models[(models["method"] == method) & (models["d"] == d)],
                                                              metric) for d in ds})
            out.append(t)
        # How much of the input each reduction keeps: PCA/KPCA report the cumulative explained-variance
        # ratio of their d components (higher is better), AE/VAE the held-out reconstruction MSE
        # (lower is better). Bold is picked separately for each of the two metrics.
        cols = [(f"d = {d}", "reconstruction mse") for d in ds]
        t = Table(f"P{table_id}_explained-variance-reconstruction",
                  f"Problem {table_id}: information kept by each reduction, mean over cities. PCA and KPCA: "
                  f"cumulative explained-variance ratio of the d components (higher is better); AE and VAE: "
                  f"held-out reconstruction MSE on standardized features (lower is better)", "Method", cols)
        for pid, base_pid, label, df in data:
            quality = df[df["model"].isna()]
            if quality.empty:
                continue
            t.add_group(label)
            for method in METHODS:
                metric = QUALITY_METRIC[method]
                q = quality[(quality["method"] == method)]
                t.add(f"{method}  ({QUALITY_LABEL[metric]})", "method",
                      {f"d = {d}": stats(q[q["d"] == d], metric) for d in ds}, metric=metric)
        if t.rows:
            out.append(t)
    return out


PROBLEM4 = {"4.1": ("1.1", "sky-condition"), "4.2": ("1.2", "output-power")}


def tables_problem4(src):
    out = []
    for pid, (base_pid, task) in PROBLEM4.items():
        df = records(src, pid)
        if df.empty:
            continue
        df["p"] = df["path"].map(lambda p: float(p[0]) if p else None)
        df["group"] = df["path"].map(lambda p: p[-1] if p else None)
        ps = sorted(df["p"].dropna().unique())
        base = records(src, base_pid)
        sup = df[df["group"] == "supervised results"]
        for metric in ("balanced accuracy", "macro f1"):
            cols = [(f"p = {p:g}", metric) for p in ps]
            at = lambda d, p: d[d["p"] == p]
            t = Table(f"P{pid}_{metric.replace(' ', '-')}",
                      f"Problem {pid}: semi-supervised {task} classification, {LABELS[metric]} vs. labeled "
                      f"fraction p (best base model per method)", "Method", cols)
            ref = best(base, metric)
            t.add(f"Fully supervised, all labels (Problem {base_pid})", "reference", {c: ref for c, _ in cols})
            t.add("Supervised, labeled part only", "baseline",
                  {c: best(at(sup[sup["model"] != "Label Spreading"], p), metric) for (c, _), p in zip(cols, ps)})
            t.add("Label spreading, labeled part only", "baseline",
                  {c: best(at(sup[sup["model"] == "Label Spreading"], p), metric, False) for (c, _), p in zip(cols, ps)})
            for label, group, show in (("Self-training", "self training results", True),
                                       ("Label spreading", "label spreading", False),
                                       ("Label spreading pseudo-labels + classifier", "label spreading stacked", True),
                                       ("Co-training", "co training results", True)):
                g = df[df["group"] == group]
                t.add(label, "method", {c: best(at(g, p), metric, show) for (c, _), p in zip(cols, ps)})
            out.append(t)
    return out


# ----------------------------------------------------------------------------- Problem 4: gain, label efficiency, AUC
P4_TASKS = [("4.1", "1.1", "Sky Condition"), ("4.2", "1.2", "Output Power")]
P4_SUPERVISED = ("Supervised, labeled part only", "supervised results")
P4_METHODS = [("Self-training", "self training results"),
              ("Label spreading", "label spreading"),
              ("Label spreading pseudo-labels + classifier", "label spreading stacked"),
              ("Co-training", "co training results")]


def problem4_frame(src, pid):
    df = records(src, pid)
    if df.empty:
        return df
    df["p"] = df["path"].map(lambda p: float(p[0]) if p else None)
    df["group"] = df["path"].map(lambda p: p[-1] if p else None)
    # 'Label Spreading' inside the supervised results is the labeled-only label-spreading control,
    # not a supervised classifier, so it is not a candidate for the supervised baseline
    return df[~((df["group"] == "supervised results") & (df["model"] == "Label Spreading"))]


def p4_curve(df, group, metric):
    """One base model per method, the one with the best mean `metric` over all labeled fractions, so
    the whole curve (and its gain and AUC) uses the same model. Returns (model, per-seed DataFrame:
    rows = seed, columns = p, values = metric averaged over the cities)."""
    g = df[df["group"] == group].dropna(subset=[metric])
    if g.empty:
        return None, None
    means = g.groupby("model")[metric].mean()
    model = means.idxmax() if HIGHER_BETTER[metric] else means.idxmin()
    per_seed = g[g["model"] == model].groupby(["seed", "p"])[metric].mean().unstack("p").sort_index(axis=1)
    return model, per_seed


def series_cell(values, signed=False, model=None):
    """mean ± std over seeds of a per-seed Series."""
    values = values.dropna()
    if values.empty:
        return None
    std = float(values.std(ddof=DDOF)) if len(values) > DDOF else float("nan")
    return {"mean": float(values.mean()), "std": std, "n": int(len(values)), "model": model, "signed": signed}


def p4_auc(per_seed):
    """Area under the label-efficiency curve per seed (trapezoid rule over the labeled fractions),
    and the same divided by the width of the p range, i.e. the curve's average height."""
    ps = np.asarray(per_seed.columns, dtype=float)
    area = per_seed.apply(lambda row: float(np.trapezoid(row.to_numpy(dtype=float), ps)), axis=1)
    return area, area / (ps[-1] - ps[0])


def tables_problem4_gain_auc(src):
    """Gain over supervised-only (method − supervised baseline trained on the labeled part only, per
    seed, both averaged over the cities) for every labeled fraction, for balanced accuracy and
    macro F1; and the area under the macro-F1 label-efficiency curve."""
    out = []
    frames = [(pid, base, label, problem4_frame(src, pid)) for pid, base, label in P4_TASKS]
    frames = [f for f in frames if not f[3].empty]
    if not frames:
        return out
    ps = sorted({p for *_, df in frames for p in df["p"].dropna().unique()})
    for metric in ("balanced accuracy", "macro f1"):
        cols = [(f"p = {p:g}", metric) for p in ps]
        t = Table(f"P4_gain_{metric.replace(' ', '-')}",
                  f"Problem 4: gain over supervised-only ({LABELS[metric]}, method − supervised classifier trained "
                  f"on the labeled part only; negative = the unlabeled data did not help)", "Method", cols)
        for pid, base, label, df in frames:
            sup_model, sup = p4_curve(df, P4_SUPERVISED[1], metric)
            if sup is None:
                continue
            t.add_group(label)
            t.add(f"{P4_SUPERVISED[0]} ({short_model(sup_model)}), absolute", "reference",
                  {f"p = {p:g}": series_cell(sup[p]) if p in sup else None for p in ps})
            for name, group in P4_METHODS:
                model, per_seed = p4_curve(df, group, metric)
                if per_seed is None:
                    continue
                gain = per_seed - sup
                show = f" ({short_model(model)})" if group not in ("label spreading",) else ""
                t.add(f"{name}{show}", "method",
                      {f"p = {p:g}": series_cell(gain[p], signed=True) if p in gain else None for p in ps})
        out.append(t)

    metric = "macro f1"
    cols = [("AUC (p = %g to %g)" % (ps[0], ps[-1]), metric), ("Mean macro F1 over p (AUC / range)", metric),
            ("AUC gain over supervised-only", metric)]
    t = Table("P4_label-efficiency-auc", "Problem 4: area under the macro-F1 label-efficiency curve "
              "(trapezoid rule over the labeled fractions; per seed, then mean ± std)", "Method", cols)
    for pid, base, label, df in frames:
        sup_model, sup = p4_curve(df, P4_SUPERVISED[1], metric)
        if sup is None:
            continue
        sup_area, sup_norm = p4_auc(sup)
        t.add_group(label)
        t.add(f"{P4_SUPERVISED[0]} ({short_model(sup_model)})", "baseline",
              {cols[0][0]: series_cell(sup_area), cols[1][0]: series_cell(sup_norm)})
        for name, group in P4_METHODS:
            model, per_seed = p4_curve(df, group, metric)
            if per_seed is None:
                continue
            area, norm = p4_auc(per_seed)
            show = f" ({short_model(model)})" if group not in ("label spreading",) else ""
            t.add(f"{name}{show}", "method", {cols[0][0]: series_cell(area), cols[1][0]: series_cell(norm),
                                              cols[2][0]: series_cell(area - sup_area, signed=True)})
    out.append(t)
    return out


def figure_problem4_label_efficiency(src, dst):
    """Macro F1 vs labeled fraction p for the supervised-only baseline and every semi-supervised method
    (one base model per method, see p4_curve), one panel per task. Points = mean over seeds of the
    city-averaged macro F1, error bars = std over seeds; the dotted line is the fully supervised
    Problem 1 model (all labels). The legend gives each curve's AUC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metric = "macro f1"
    frames = [(pid, base, label, problem4_frame(src, pid)) for pid, base, label in P4_TASKS]
    frames = [f for f in frames if not f[3].empty]
    if not frames:
        return None
    fig, axes = plt.subplots(1, len(frames), figsize=(5.6 * len(frames), 5.0))
    axes = np.atleast_1d(axes)
    styles = [("black", "s", "--")] + [(c, "o", "-") for c in ("tab:blue", "tab:orange", "tab:green", "tab:red")]
    for ax, (pid, base, label, df) in zip(axes, frames):
        for (name, group), (color, marker, ls) in zip([P4_SUPERVISED] + P4_METHODS, styles):
            model, per_seed = p4_curve(df, group, metric)
            if per_seed is None:
                continue
            ps = np.asarray(per_seed.columns, dtype=float)
            area, _ = p4_auc(per_seed)
            show = f" ({short_model(model)})" if group != "label spreading" else ""
            ax.errorbar(ps, per_seed.mean(), yerr=per_seed.std(ddof=DDOF) if len(per_seed) > DDOF else None,
                        color=color, marker=marker, linestyle=ls, capsize=3,
                        label=f"{name}{show}, AUC {area.mean():.3f}")
        ref = best(records(src, base), metric)
        if ref:
            ax.axhline(ref["mean"], color="grey", linestyle=":", linewidth=1.2,
                       label=f"Fully supervised, all labels ({ref['model']}): {ref['mean']:.3f}")
        ax.set_xticks(ps, [f"{p:.0%}" for p in ps])
        ax.set_xlabel("Fraction of training labels")
        ax.set_ylabel("Macro F1 (mean over cities)")
        ax.set_title(f"{label} ({pid})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)  # below, off the curves
    fig.suptitle("Problem 4: label-efficiency curves (macro F1 vs. labeled fraction; error bars = std over seeds)",
                 fontsize=10)
    fig.tight_layout()
    os.makedirs(dst, exist_ok=True)
    path = os.path.join(dst, "P4_label-efficiency_macro-f1.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


PROBLEM5 = {"5.1": ("1.1", "sky-condition"), "5.2": ("1.2", "output-power")}
P5_ROWS = [("Zero-shot, best scikit-learn model", "zero-shot", "baseline", True),
           ("Zero-shot, PyTorch MLP", "zero-shot torch", "baseline", False),
           ("Few-shot, Random Forest on k target samples", "few-shot RF", "baseline", False),
           ("Few-shot, MLP on k target samples", "few-shot MLP", "baseline", False),
           ("Output recalibration", "Output Recalibrate", "method", False),
           ("Source prediction as a feature", "Prediction as Feature", "method", False),
           ("Fine-tuning, head only", "Head-only Fine-Tuning", "method", False),
           ("Fine-tuning, full network", "Full Fine-Tuning", "method", False)]


def tables_problem5(src):
    out = []
    for pid, (base_pid, task) in PROBLEM5.items():
        df = problem5_records(src, pid)
        if df.empty:
            continue
        ks = sorted(int(k) for k in df["k"].dropna().unique())
        metric = "balanced accuracy"
        cols = [(f"k = {k}", metric) for k in ks]
        t = Table(f"P{pid}_{metric.replace(' ', '-')}",
                  f"Problem {pid}: transfer Davis6 to Amherst, {task} classification, {LABELS[metric]} "
                  f"vs. number of labeled target samples k", "Method", cols)
        base = records(src, base_pid)
        ref = best(base[base["city"].str.lower() == "amhst"], metric)
        t.add(f"In-domain, all Amherst labels (Problem {base_pid})", "reference", {c: ref for c, _ in cols})
        for label, group, kind, show in P5_ROWS:
            g = df[df["group"] == group]
            if g["k"].isna().all():       # zero-shot: does not depend on k
                c = best(g, metric, show) if show else stats(g, metric)
                t.add(label, kind, {col: c for col, _ in cols})
            else:
                t.add(label, kind, {col: stats(g[g["k"] == k], metric) for (col, _), k in zip(cols, ks)})
        out.append(t)
    return out


# Only the four transfer-learning methods; zero-shot is left out of the gain comparison
P5_GAIN_ROWS = [("Output recalibration", "Output Recalibrate", "method"),
                ("Source prediction as a feature", "Prediction as Feature", "method"),
                ("Fine-tuning, head only", "Head-only Fine-Tuning", "method"),
                ("Fine-tuning, full network", "Full Fine-Tuning", "method")]


def tables_problem5_gain(src):
    """Transfer gain for each Problem 5 part, as defined in solutions.py: method − target-only
    baseline, where the baseline is the better of the few-shot Random Forest and few-shot MLP trained
    on the same k Amherst samples. Computed per seed from the stored means (so every seed uses the
    same formula), then mean ± std over seeds. Positive = transferring from Davis6 helped.
    Only the four transfer-learning methods are compared; zero-shot results are not included."""
    metric = "balanced accuracy"
    out = []
    for pid, (base_pid, task) in PROBLEM5.items():
        df = problem5_records(src, pid)
        if df.empty:
            continue
        ks = sorted(int(k) for k in df["k"].dropna().unique())
        per_seed = lambda g: g.groupby("seed")[metric].mean()          # one target city (Amherst)
        fewshot = {m: df[df["group"] == f"few-shot {m}"] for m in ("RF", "MLP")}

        def baseline(k):
            """Per seed: the better few-shot model at this k (as in solutions.py), and which one it was."""
            series = {m: per_seed(g[g["k"] == k]) for m, g in fewshot.items() if not g[g["k"] == k].empty}
            if not series:
                return None, None
            both = pd.DataFrame(series)
            winner = both.mean().idxmax()
            return both.max(axis=1), winner

        cols = [(f"k = {k}", metric) for k in ks]
        t = Table(f"P{pid}_transfer-gain",
                  f"Problem {pid}: transfer gain, Davis6 to Amherst, {task} classification. Balanced accuracy "
                  f"of each method − target-only baseline (better of few-shot RF / MLP on the same k Amherst "
                  f"samples); positive = transfer helped", "Method", cols)
        base_cells, gains = {}, {label: {} for label, _, _ in P5_GAIN_ROWS}
        for (col, _), k in zip(cols, ks):
            base, winner = baseline(k)
            if base is None:
                continue
            base_cells[col] = series_cell(base, model=winner)
            for label, group, _ in P5_GAIN_ROWS:
                g = df[(df["group"] == group) & (df["k"] == k)]
                if g.empty:
                    continue
                values = per_seed(g)
                gains[label][col] = series_cell(values - base, signed=True)
        t.add("Target-only baseline (few-shot), absolute", "reference", base_cells)
        for label, _, kind in P5_GAIN_ROWS:
            t.add(label, kind, gains[label])
        out.append(t)
    return out


# ----------------------------------------------------------------------------- 3-year vs 6-year
YEAR_PAIRS = [("davis", "Davis"), ("huron", "Huron"), ("lajolla", "La Jolla"), ("sntbarb", "Santa Barbara")]


def _pick_best(df, metric, keys):
    """The combination of `keys` (e.g. d and base model) with the best mean over cities and seeds."""
    means = df.groupby(keys)[metric].mean()
    best_key = means.idxmax() if HIGHER_BETTER[metric] else means.idxmin()
    return best_key if isinstance(best_key, tuple) else (best_key,)


def tables_years(src):
    """Ablation: each 3-year dataset vs. its 6-year counterpart (Amherst has no pair and is left out),
    for the best model of each problem: Random Forest (1), MLP Regressor same-city (2.1), AE (3),
    self-training (4). Where a setting still has a choice (the AE's d and base model, the
    self-training base model) it is fixed to the best one over the 8 paired datasets, so all four
    cities use the same configuration. Cells: mean ± std over seeds. Bold = the better of each pair.
    The mean difference (6-year − 3-year), averaged over the 4 cities per seed, then mean ± std over
    seeds, goes in a second, narrow table (P_3yr-vs-6yr_difference) with the same rows, so the main
    table fits the page width.
    Problem 5 is not included: it only transfers Davis6 -> Amherst, so it has no 3-year run."""
    paired = [f"{c}{y}" for c, _ in YEAR_PAIRS for y in (3, 6)]
    cols = [(f"{name} {y}-yr", "balanced accuracy") for _, name in YEAR_PAIRS for y in (3, 6)]
    t = Table("P_3yr-vs-6yr", "3-year vs. 6-year datasets for the best model of each problem "
              "(balanced accuracy unless marked nRMSE)", "Problem / model", cols)
    diff_col = "Mean difference (6-yr − 3-yr)"
    t_diff = Table("P_3yr-vs-6yr_difference", "Mean difference 6-year − 3-year over Davis, Huron, La Jolla "
                   "and Santa Barbara (balanced accuracy: positive = 6-year better; nRMSE: negative = "
                   "6-year better)", "Problem / model", [(diff_col, "balanced accuracy")], bold=False)
    bold = set()

    def add_group(label):
        t.add_group(label)
        t_diff.add_group(label)

    def add_row(label, df, metric):
        """df: one value per (seed, city) in column `metric`."""
        df = df[df["city"].isin(paired)]
        if df.empty:
            return
        cells = {}
        for code, name in YEAR_PAIRS:
            for y in (3, 6):
                cells[f"{name} {y}-yr"] = stats(df[df["city"] == f"{code}{y}"], metric)
        wide = df.groupby(["seed", "city"])[metric].mean().unstack("city")
        diffs = [wide[f"{c}6"] - wide[f"{c}3"] for c, _ in YEAR_PAIRS if f"{c}3" in wide and f"{c}6" in wide]
        if diffs:
            per_seed = pd.concat(diffs, axis=1).mean(axis=1).dropna()
            std = float(per_seed.std(ddof=DDOF)) if len(per_seed) > DDOF else float("nan")
            t_diff.add(label, "method", {diff_col: {"mean": float(per_seed.mean()), "std": std,
                                                    "n": int(len(per_seed)), "model": None, "signed": True}},
                       metric=metric if metric != "balanced accuracy" else None)
        else:
            t_diff.add(label, "method", {})
        i = len(t.rows)
        t.add(label, "method", cells, metric=metric if metric != "balanced accuracy" else None)
        for _, name in YEAR_PAIRS:
            a, b = cells.get(f"{name} 3-yr"), cells.get(f"{name} 6-yr")
            if a and b and a["mean"] != b["mean"]:
                better = max if HIGHER_BETTER[metric] else min
                bold.add((i, better((f"{name} 3-yr", a["mean"]), (f"{name} 6-yr", b["mean"]), key=lambda x: x[1])[0]))

    acc, nrmse = "balanced accuracy", "normalized rmse"     # key as stored in the results
    # Problem 1: Random Forest
    add_group("Problem 1: Random Forest")
    for pid, label in PROBLEM1:
        df = records(src, pid)
        add_row(f"{label}", df[df["model"] == "Random Forest"], acc)
    # Problem 2: MLP Regressor, same-city only
    add_group("Problem 2: MLP Regressor")
    df = records(src, "2.1")
    add_row("Same-city (nRMSE)", df[df["model"].fillna("").str.contains("Perceptron Regressor")], nrmse)
    # Problem 3: AE, best d and base model over the paired datasets
    add_group("Problem 3: Autoencoder")
    for pid, label, metric in (("3.1.1", "Sky Condition", acc), ("3.1.2", "Output Power", acc),
                               ("3.2.1", "Same-city (nRMSE)", nrmse)):
        df = problem3_records(src, pid)
        if df.empty:
            continue
        ae = df[(df["method"] == "AE") & df["model"].notna() & df["city"].isin(paired)]
        d, model = _pick_best(ae[ae["d"] == 5], metric, ["d", "model"])
        d = 5
        add_row(f"{label}, d = {int(d)}, {short_model(model)}",
                ae[(ae["d"] == d) & (ae["model"] == model)], metric)
    # Problem 4: self-training, best base model over the paired datasets, every labeled fraction p
    add_group("Problem 4: Self-training")
    for pid, label in (("4.1", "Sky Condition"), ("4.2", "Output Power")):
        df = records(src, pid)
        if df.empty:
            continue
        df["p"] = df["path"].map(lambda p: float(p[0]) if p else None)
        st = df[(df["path"].map(lambda p: p[-1] if p else None) == "self training results") & df["city"].isin(paired)]
        (model,) = _pick_best(st, acc, ["model"])
        for p_ in sorted(st["p"].dropna().unique()):
            add_row(f"{label}, {short_model(model)}, p = {p_:g}", st[(st["p"] == p_) & (st["model"] == model)], acc)
    t.bold_cells = bold
    return [t, t_diff] if t.rows else []


# ----------------------------------------------------------------------------- main
MAX_SEEDS = 0


def regroup_if_stale(results_dir, compiled_dir):
    """Recompile results_by_problem/ with group_results.py when any raw result file is newer than
    the compiled files (e.g. a rerun of one seed or one problem), so the tables never use old data."""
    if not os.path.isdir(results_dir):
        return
    raw = [os.path.join(root, f) for root, _, files in os.walk(results_dir)
           for f in files if f.endswith("_results.json")]
    compiled = glob.glob(os.path.join(compiled_dir, "*", "*_results.json"))
    if not raw:
        return
    newest_raw = max(os.path.getmtime(f) for f in raw)
    if compiled and newest_raw <= min(os.path.getmtime(f) for f in compiled):
        return
    import subprocess
    import sys
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "group_results.py")
    print(f"{results_dir}/ has results newer than {compiled_dir}/: recompiling with group_results.py")
    subprocess.run([sys.executable, script, "--src", results_dir, "--dst", compiled_dir, "--clean"], check=True)
    print()


def main():
    global DDOF, MAX_SEEDS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="results_by_problem", help="compiled files from group_results.py")
    parser.add_argument("--dst", default="report_tables", help="output folder (default: report_tables)")
    parser.add_argument("--ddof", type=int, default=1, choices=[0, 1], help="1 = sample std (default), 0 = population std")
    parser.add_argument("--no-png", action="store_true", help="skip the PNG renderings")
    parser.add_argument("--clean", action="store_true", help="delete --dst first, so tables from older runs don't linger")
    parser.add_argument("--results", default="results", help="raw results folder, used to check that --src is up to date")
    parser.add_argument("--no-regroup", action="store_true",
                        help="don't rerun group_results.py when --results has newer files than --src")
    args = parser.parse_args()
    if args.clean and os.path.isdir(args.dst):
        # Empty the folder rather than deleting it: Windows refuses to remove a folder that is open
        # in Explorer/VS Code or being synced by OneDrive.
        import shutil
        for entry in os.scandir(args.dst):
            try:
                shutil.rmtree(entry.path) if entry.is_dir() else os.remove(entry.path)
            except OSError as e:
                print(f"Could not delete {entry.path} ({e}); it will be overwritten if still produced")
    DDOF = args.ddof
    if not args.no_regroup:
        regroup_if_stale(args.results, args.src)
    if not os.path.isdir(args.src):
        parser.error(f"{args.src} not found: run group_results.py first")
    MAX_SEEDS = max(len(load_seeds(args.src, pid)) for pid in os.listdir(args.src)
                    if os.path.isdir(os.path.join(args.src, pid)))

    tables = []
    for builder in (tables_problem1, tables_problem1_per_class, tables_problem2, tables_problem3,
                    tables_problem4, tables_problem4_gain_auc, tables_problem5, tables_problem5_gain,
                    tables_years):
        try:
            tables += builder(args.src)
        except Exception as e:                       # one bad problem should not stop the others
            print(f"!! {builder.__name__} failed: {type(e).__name__}: {e}")
    # Skip tables with no data rows (e.g. a problem whose results are missing from --src)
    tables = [t for t in tables if any(kind != "group" for _, kind, _ in t.rows)]

    all_md, all_rows = [], []
    for t in tables:
        md, rows = write_table(t, args.dst, not args.no_png)
        all_md.append(md)
        all_rows += rows
    with open(os.path.join(args.dst, "all_tables.md"), "w", encoding="utf-8") as f:
        f.write(f"Mean ± std over {MAX_SEEDS} seeds of the per-seed mean over cities (ddof={DDOF}). "
                "Best value per column in bold; reference rows in italics. "
                "(model) = best base model for that cell; [n=…] = fewer seeds than the rest.\n\n")
        f.write("\n".join(all_md))
    pd.DataFrame(all_rows).to_csv(os.path.join(args.dst, "all_tables.csv"), index=False, encoding="utf-8-sig")

    print(f"Wrote {len(tables)} tables to {args.dst}/ (.csv, .md, .tex{'' if args.no_png else ', .png'})")
    if not args.no_png:
        try:
            fig_path = figure_problem1_per_class(args.src, args.dst)
            if fig_path:
                print(f"Wrote figure {fig_path} (bar chart; the matching table is P1_random-forest_per-class)")
        except Exception as e:
            print(f"!! figure_problem1_per_class failed: {type(e).__name__}: {e}")
        try:
            fig_path = figure_problem1_confusion(args.src, args.dst)
            if fig_path:
                print(f"Wrote figure {fig_path} (summed counts and row % in P1_random-forest_confusion.csv)")
        except Exception as e:
            print(f"!! figure_problem1_confusion failed: {type(e).__name__}: {e}")
        try:
            fig_path = figure_problem4_label_efficiency(args.src, args.dst)
            if fig_path:
                print(f"Wrote figure {fig_path} (AUC values in P4_label-efficiency-auc)")
        except Exception as e:
            print(f"!! figure_problem4_label_efficiency failed: {type(e).__name__}: {e}")
    for t in tables:
        missing = sum(1 for _, kind, cells in t.rows for c, _ in t.columns if kind != "group" and not cells.get(c))
        short = sum(1 for _, _, cells in t.rows for c, _ in t.columns if cells.get(c) and cells[c]["n"] < MAX_SEEDS)
        note = "".join([f"  {missing} n/a" if missing else "", f"  {short} with n<{MAX_SEEDS}" if short else ""])
        print(f"   {t.name}{note}")


if __name__ == "__main__":
    main()
