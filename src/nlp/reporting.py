"""Render the figures and write the comparison from measured experiment outputs."""

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"distilbert": "DistilBERT", "bert": "BERT"}
COLORS = {"distilbert": "#087c71", "bert": "#3456a0"}


def figures(folder, history, matrices, labels):
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    for key, group in history.groupby("model", sort=False):
        color, name = COLORS[key], NAMES[key]
        for col, style, split in [("train_loss", "-", "train"), ("validation_loss", "--", "val.")]:
            loss_ax.plot(group.epoch, group[col], style, color=color, marker="o", label=f"{name} {split}")
        f1_ax.plot(group.epoch, group.validation_macro_f1, color=color, marker="o", label=name)
    for ax, title in [(loss_ax, "Cross-entropy loss"), (f1_ax, "Validation Macro F1")]:
        ax.set(xlabel="Epoch", ylabel=title, xticks=sorted(history.epoch.unique()))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    f1_ax.set_ylim(0, 1.03)
    fig.savefig(folder / "learning_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), layout="constrained")
    scale = max(int(m.max()) for m in matrices.values())
    wrapped = [textwrap.fill(label, 14) for label in labels]
    for ax, (key, matrix) in zip(axes, matrices.items(), strict=True):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=scale)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted queue",
               ylabel="True queue", title=NAMES[key])
        ax.set_xticklabels(wrapped, fontsize=8, rotation=32, ha="right")
        ax.set_yticklabels(wrapped, fontsize=8)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", color="white" if count > scale * 0.55 else "#16222e")
    fig.savefig(folder / "confusion_matrices.png", dpi=170)
    plt.close(fig)


def write_comparison(folder, table, records, matrices, labels, plan, test_size):
    history = pd.DataFrame([{"model": key, **row} for key, rec in records.items() for row in rec["history"]])
    history.to_csv(folder / "training_history.csv", index=False)
    figures(folder, history, matrices, labels)
    d, b = (table.set_index("model").loc[k] for k in ("distilbert", "bert"))
    chosen = NAMES[plan["integration_model"]]
    lines = [
        "# Fine-tuned encoders for email routing", "",
        f"Both encoders classified the same {test_size} emails in the supplied test split. "
        f"Validation Macro F1 selected {chosen} for integration before test inference.", "",
        "| Model | Best epoch | Validation Macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table.itertuples():
        lines.append(f"| {NAMES[r.model]} | {r.best_epoch} | {r.best_validation_macro_f1:.4f} | "
                     f"{r.accuracy:.4f} | {r.macro_precision:.4f} | {r.macro_recall:.4f} | {r.macro_f1:.4f} |")
    lines += ["", "| Model | Parameters | Weights (MiB) | Fit time (min) | Median latency (ms) | p95 latency (ms) |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in table.itertuples():
        lines.append(f"| {NAMES[r.model]} | {r.parameters:,} | {r.weight_mib:.1f} | {r.fit_wall_seconds/60:.2f} | "
                     f"{r.latency_median_ms:.2f} | {r.latency_p95_ms:.2f} |")
    lines += ["", "## Quality and cost", "",
              f"The signed difference in test Macro F1 (BERT minus DistilBERT) was "
              f"{100*(b.macro_f1-d.macro_f1):+.2f} percentage points. BERT used "
              f"{b.fit_wall_seconds/d.fit_wall_seconds:.2f} times the fit time and "
              f"{b.latency_median_ms/d.latency_median_ms:.2f} times the median per-email latency of DistilBERT. "
              "These are paired-split observations from one seed on this device.", "",
              "Fit time includes both epochs, validation and best-checkpoint writes. The size column counts the "
              "serialized weights. Latency covers tokenization, transfer, forward pass and result construction "
              "with a resident model on MPS, batch size one, eight warm-ups and the next 64 validation emails.", "",
              "## Routing errors", ""]
    for key, matrix in matrices.items():
        off = matrix.copy()
        np.fill_diagonal(off, 0)
        errors = int(off.sum())
        if errors:
            pairs = np.argwhere(off == off.max())
            pairs_text = ", ".join(f"{labels[i]} → {labels[j]}" for i, j in pairs)
            lines.append(f"- {NAMES[key]} misrouted {errors} emails. The most frequent directed confusion "
                         f"({int(off.max())} emails per pair) was {pairs_text}.")
        else:
            lines.append(f"- {NAMES[key]} classified every email in this test split correctly.")
    lines += ["", "Macro metrics give each queue equal weight. Undersampling changes the class priors, and "
              "shared wording across templates can persist after exact deduplication. Production traffic and "
              "calibration require separate evidence.", "",
              "To align classical ML or LLM results, use the test CSV hash in `evaluation.json` and the zero-based row "
              "index and text hash in each prediction file. Recompute all metrics on the same intersection for a subset comparison.", ""]
    (folder / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
