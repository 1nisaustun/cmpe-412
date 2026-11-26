"""Score the LLM experiments and compare them with the fine-tuned Transformers.

    python -m src.llm.evaluate

For every results/llm/<experiment>/responses.jsonl this writes, next to it:
  test_predictions.csv     same columns and row order as results/nlp/optimized/*/test_predictions.csv
                           (confidence and prob_* are empty: the LLM gives no probabilities)
  metrics.json             accuracy, macro P/R/F1, per-class report, parse errors, timing, tokens, cost
  classification_report.csv
  confusion_matrix.png
and results/llm/comparison.csv plus results/llm/error_analysis.md.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "artifacts" / "llm" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from .classifier import LABELS, RESULTS, ROOT, read_split

IDS = list(LABELS)
NLP = ROOT / "results" / "nlp" / "optimized"
COLUMNS = ["test_row_index", "text_sha256", "true_label_id", "true_label", "predicted_label_id",
           "predicted_label", "confidence", "prob_0", "prob_1", "prob_2", "prob_3", "prob_4"]


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y_true, y_pred):
    """Parse errors (None) count as wrong predictions."""
    y_pred = [-1 if p is None else p for p in y_pred]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=IDS, average="macro", zero_division=0)
    acc = sum(t == q for t, q in zip(y_true, y_pred)) / len(y_true)
    return {"accuracy": acc, "macro_precision": p, "macro_recall": r, "macro_f1": f}


def plot_confusion(matrix, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    short = ["Tech", "Billing", "Returns", "Outages", "Sales"]
    ax.set_xticks(range(5), short)
    ax.set_yticks(range(5), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, matrix[i][j], ha="center", va="center",
                    color="white" if matrix[i][j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_experiment(folder, test_rows):
    with (folder / "responses.jsonl").open(encoding="utf-8") as f:
        recs = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["test_row_index"])
    idx = [r["test_row_index"] for r in recs]
    y_true = [test_rows[i]["label_id"] for i in idx]
    y_pred = [r["label_id"] for r in recs]

    with (folder / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i, t, p in zip(idx, y_true, y_pred):
            text = test_rows[i]["text"]
            w.writerow([i, hashlib.sha256(text.encode("utf-8")).hexdigest(), t, LABELS[t],
                        "" if p is None else p, "parse_error" if p is None else LABELS[p], "", "", "", "", "", ""])

    safe_pred = [-1 if p is None else p for p in y_pred]
    report = classification_report(y_true, safe_pred, labels=IDS, target_names=list(LABELS.values()),
                                   output_dict=True, zero_division=0)
    with (folder / "classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1_score", "support"])
        for name in list(LABELS.values()) + ["macro avg", "weighted avg"]:
            row = report[name]
            w.writerow([name, row["precision"], row["recall"], row["f1-score"], row["support"]])

    matrix = confusion_matrix(y_true, safe_pred, labels=IDS)
    plot_confusion(matrix, f"{folder.name} (n={len(idx)})", folder / "confusion_matrix.png")

    seconds = [r["seconds"] for r in recs]
    prompt_tokens = sum(r["prompt_eval_count"] for r in recs)
    output_tokens = sum(r["eval_count"] for r in recs)
    metrics = {
        "experiment": folder.name,
        "model": recs[0]["model"],
        "mode": recs[0]["mode"],
        "test_rows": len(idx),
        "test_csv_sha256": file_sha256(ROOT / "data" / "processed" / "test.csv"),
        **scores(y_true, y_pred),
        "parse_errors": sum(p is None for p in y_pred),
        "retried_rows": sum(r["attempts"] > 1 for r in recs),
        "per_class": {name: {k: report[name][k] for k in ("precision", "recall", "f1-score", "support")}
                      for name in LABELS.values()},
        "confusion_matrix": matrix.tolist(),
        "mean_seconds_per_email": sum(seconds) / len(seconds),
        "median_seconds_per_email": sorted(seconds)[len(seconds) // 2],
        "total_seconds": sum(seconds),
        "prompt_eval_count_total": prompt_tokens,
        "eval_count_total": output_tokens,
        "prompt_eval_count_mean": prompt_tokens / len(recs),
        "eval_count_mean": output_tokens / len(recs),
        "cost_usd": 0.0,
        "hardware": "Intel Core i7-9750H CPU, 16 GB RAM, no GPU (Ollama, Q4_K_M weights)",
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics, dict(zip(idx, y_pred))


def transformer_scores(name, keep):
    """Recompute a fine-tuned model's metrics from its prediction file on the given rows."""
    with (NLP / name / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["test_row_index"]) in keep]
    return scores([int(r["true_label_id"]) for r in rows], [int(r["predicted_label_id"]) for r in rows]), len(rows)


def error_analysis(test_rows, preds_by_exp, metrics_by_exp):
    lines = ["# LLM error analysis", ""]
    for exp, preds in preds_by_exp.items():
        m = metrics_by_exp[exp]
        cm = m["confusion_matrix"]
        pairs = sorted(((cm[i][j], i, j) for i in IDS for j in IDS if i != j), reverse=True)[:3]
        lines += [f"## {exp}", "", f"Misrouted: {sum(test_rows[i]['label_id'] != p for i, p in preds.items())} of "
                  f"{len(preds)} (parse errors: {m['parse_errors']}).", "", "Most frequent confusions (true → predicted):", ""]
        lines += [f"- {LABELS[i]} → {LABELS[j]}: {n}" for n, i, j in pairs]
        lines.append("")

    # Six examples: wrong in the few-shot run, two from each of its top three confusion pairs.
    exp = [e for e in preds_by_exp if e.endswith("few_shot")][0]
    zero = [e for e in preds_by_exp if e.endswith("zero_shot")][0]
    cm = metrics_by_exp[exp]["confusion_matrix"]
    pairs = sorted(((cm[i][j], i, j) for i in IDS for j in IDS if i != j), reverse=True)[:3]
    lines += [f"## Example misclassifications ({exp})", ""]
    for _, ti, pj in pairs:
        hits = [i for i, p in preds_by_exp[exp].items() if test_rows[i]["label_id"] == ti and p == pj][:2]
        for i in hits:
            text = " ".join(test_rows[i]["text"].split())
            zp = preds_by_exp[zero].get(i)
            lines += [f"**Row {i}**: true *{LABELS[ti]}*, few-shot *{LABELS[pj]}*, "
                      f"zero-shot *{LABELS[zp] if zp is not None else 'parse_error'}*", "",
                      f"> {text[:400]}{'…' if len(text) > 400 else ''}", ""]
    (RESULTS / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    test_rows = read_split("test")
    folders = sorted(p.parent for p in RESULTS.glob("*/responses.jsonl"))
    metrics_by_exp, preds_by_exp = {}, {}
    for folder in folders:
        metrics_by_exp[folder.name], preds_by_exp[folder.name] = evaluate_experiment(folder, test_rows)

    keep = set.intersection(*(set(p) for p in preds_by_exp.values()))
    rows = []
    for exp, m in metrics_by_exp.items():
        rows.append({"method": exp, "model": m["model"], "approach": m["mode"].replace("_", "-") + " prompting",
                     "test_rows": m["test_rows"], **{k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                     "parse_errors": m["parse_errors"], "mean_seconds_per_email": m["mean_seconds_per_email"],
                     "total_minutes": m["total_seconds"] / 60, "prompt_tokens_total": m["prompt_eval_count_total"],
                     "output_tokens_total": m["eval_count_total"], "cost_usd": 0.0})
    for name in ("distilbert", "bert"):
        s, n = transformer_scores(name, keep)
        rows.append({"method": f"{name}_finetuned", "model": name, "approach": "fine-tuned (results/nlp/optimized)",
                     "test_rows": n, **s, "parse_errors": "", "mean_seconds_per_email": "", "total_minutes": "",
                     "prompt_tokens_total": "", "output_tokens_total": "", "cost_usd": 0.0})
    with (RESULTS / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    error_analysis(test_rows, preds_by_exp, metrics_by_exp)
    for r in rows:
        print(f"{r['method']:28s} n={r['test_rows']}  acc={r['accuracy']:.4f}  macroF1={r['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
