"""Evaluate the two validation-selected exports. This entry point performs inference only."""

import argparse
import gc
import hashlib
import tempfile
from pathlib import Path

from . import common as c
from .evaluate import check_exports, score_model
from .followup import model_directory, settings_for
from .inference import EmailClassifier, verify_reload
from .reporting import NAMES, figures
from .train import checked_manifest

from filelock import FileLock
import numpy as np
import pandas as pd
import torch


def freeze_models(bundle_root):
    followup = c.RESULTS / "followup"
    validation = pd.read_csv(followup / "validation_comparison.csv", float_precision="round_trip")
    previous = c.read_json(followup / "selection.json")
    identities = {(r["stage"], r["model"]): r["manifest_sha256"] for r in previous["candidates"]}
    candidates, records, directories = {}, {}, {}
    for key in c.SPECS:
        scores = validation[validation.model == key]
        best = scores.loc[scores.validation_macro_f1.idxmax()]
        source = model_directory(best.stage, key)
        directory = source if bundle_root is None else bundle_root / key
        record = checked_manifest(key, directory=directory, settings=settings_for(best.stage))
        manifest_sha = c.sha256(directory / "training.json")
        if manifest_sha != identities[best.stage, key] or int(best.best_epoch) != record["best_epoch"]:
            raise ValueError(f"Validation history and checkpoint disagree for {key}.")
        np.testing.assert_allclose(best.validation_macro_f1, record["best_validation_macro_f1"], rtol=0, atol=1e-12)
        candidates[key] = {"stage": best.stage, "bundle_subdir": key, "source_directory": source.relative_to(c.ROOT).as_posix(),
                           "best_epoch": record["best_epoch"], "validation_macro_f1": record["best_validation_macro_f1"],
                           "base_checkpoint": record["checkpoint"], "revision": record["revision"], "protocol": record["protocol"],
                           "weight_sha256": record["files_sha256"]["model.safetensors"], "manifest_sha256": manifest_sha}
        records[key], directories[key] = record, directory
    chosen = max(records, key=lambda k: (records[k]["best_validation_macro_f1"], -records[k]["parameters"]))
    if previous["model"] != chosen or previous["weight_sha256"] != candidates[chosen]["weight_sha256"]:
        raise ValueError("The deployment choice differs from the archived validation winner.")
    plan = {"integration_model": chosen, "models": candidates, "selection_metric": "validation_macro_f1",
            "holdout_status": "revisited after the baseline test results were known"}
    path = c.RESULTS / "optimized_selection.json"
    if path.exists():
        if c.read_json(path) != plan:
            raise ValueError("A different final selection has already been recorded.")
    else:
        c.write_json(path, plan)
    return plan, records, directories


def smoke(directory, mapping, device):
    cases = [("Invoice query", "My subscription was charged twice this month."),
             ("Connection issue", "Our office has been unable to connect to the service since noon."),
             ("Return request", "How can I return the item I purchased last week?")]
    texts = [f"{s}\n{b}" for s, b in cases]
    router = EmailClassifier(directory, device)
    expected = router.probabilities(texts)
    sample = router.predict_email(*cases[0])
    assert sample == router.predict(texts[0])
    assert router.predict_email(None, cases[1][1]) == router.predict(cases[1][1])
    try:
        router.predict_email(" ", None)
    except ValueError:
        pass
    else:
        raise ValueError("Blank email was accepted.")
    del router
    gc.collect()
    torch.mps.empty_cache()
    return {**verify_reload(directory, texts, expected, mapping, device), "blank_rejected": True,
            "subject_optional": True, "example_subject": cases[0][0], "example_body": cases[0][1],
            "example_output": sample}


def write_report(folder, combined, matrices, labels, chosen, test_size):
    lines = ["# Final Transformer evaluation", "",
             f"Validation Macro F1 selected {NAMES[chosen]} for integration. Both frozen encoders classified the same "
             f"{test_size} held-out emails in their original order. The two-epoch test results were already known "
             "when further optimization was proposed. The final test is a revisited holdout, and the validation-selected "
             "checkpoint identities were fixed before this scoring pass.", "",
             "| Run | Encoder | Selected epoch | Validation Macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in combined.itertuples():
        lines.append(f"| {r.experiment} | {NAMES[r.model]} | {r.best_epoch} | {r.best_validation_macro_f1:.4f} | "
                     f"{r.accuracy:.4f} | {r.macro_precision:.4f} | {r.macro_recall:.4f} | {r.macro_f1:.4f} |")
    lines += ["", "| Run | Encoder | Fit (min) | Single-email median (ms) | p95 (ms) | Weight size (MiB) |",
              "|---|---|---:|---:|---:|---:|"]
    for r in combined.itertuples():
        lines.append(f"| {r.experiment} | {NAMES[r.model]} | {r.fit_wall_seconds/60:.2f} | "
                     f"{r.latency_median_ms:.2f} | {r.latency_p95_ms:.2f} | {r.weight_mib:.1f} |")
    lines += ["", "Fit time comes from the original training logs, including validation and checkpoint writes. "
              "Latency includes tokenization and prediction with one resident model on MPS, batch size one, "
              "eight validation warm-ups and the next 64 validation emails. Baseline latency was measured in the earlier session.", ""]
    for key, mat in matrices.items():
        pair = combined[combined.model == key].set_index("experiment")
        delta = 100*(pair.loc["Optimized", "macro_f1"]-pair.loc["Baseline", "macro_f1"])
        off = mat.copy()
        np.fill_diagonal(off, 0)
        tied = ", ".join(f"{labels[i]} → {labels[j]}" for i, j in np.argwhere(off == off.max()))
        lines.append(f"- {NAMES[key]} changed by {delta:+.2f} test Macro F1 percentage points. "
                     f"It misrouted {int(off.sum())} emails. The largest directed confusion was {tied} "
                     f"({int(off.max())} per pair).")
    lines += ["", "## Scope and limitations", "",
              "The balanced English split and one training seed limit generalization to live traffic. "
              "Queue meanings and wording overlap. Softmax confidence is uncalibrated. The 0.70 validation target "
              "was missed. Classical and LLM results belong to the respective workstreams. For a later subset "
              "comparison, align on the test CSV hash, row index and text hash before recomputing metrics.", "",
              "DeBERTa-v3-small stopped during the first training epoch when the MPS backward pass ran out of "
              "memory. The run produced no completed epoch or validated checkpoint. It has no final performance score.", ""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(bundle_root=None):
    plan, records, dirs = freeze_models(bundle_root)
    frozen_sha = c.sha256(c.RESULTS / "optimized_selection.json")
    final, baseline = c.RESULTS / "optimized", c.RESULTS / "final"
    test_sha = c.sha256(c.DATA / "test.csv")
    archived = c.read_json(baseline / "evaluation.json")
    if test_sha != archived["test_csv_sha256"]:
        raise ValueError("Test CSV differs from the two-epoch reference.")
    if final.exists():
        saved = c.read_json(final / "evaluation.json")
        if (frozen_sha, test_sha) != (saved["selection_sha256"], saved["test_csv_sha256"]):
            raise ValueError("Existing final evaluation uses different checkpoints or data.")
        for name, digest in saved["output_sha256"].items():
            if c.sha256(final / name) != digest:
                raise ValueError(f"Changed final evaluation file: {name}")
        print(f"Verified completed final evaluation in {final}.")
        return
    test_rows, val_rows = c.read_split("test"), c.read_split("validation")
    if len(test_rows) != c.SPLIT_SIZES["test"]:
        raise ValueError("Incomplete test split.")
    mapping = c.label_mapping()
    labels = sorted(mapping, key=mapping.get)
    keys = pd.DataFrame({"test_row_index": range(len(test_rows)),
                         "text_sha256": [hashlib.sha256(r["text"].encode()).hexdigest() for r in test_rows],
                         "true_label_id": [r["label_id"] for r in test_rows], "true_label": [r["label"] for r in test_rows]})
    check_exports(baseline, keys, labels)
    device = c.require_mps()
    with tempfile.TemporaryDirectory(prefix=".final-evaluation-", dir=c.RESULTS) as tmp:
        folder = Path(tmp) / "optimized"
        folder.mkdir()
        scores, matrices, checks = [], {}, {}
        for key, rec in records.items():
            score, matrices[key] = score_model(key, folder, rec, test_rows, val_rows, labels, keys, device, model_dir=dirs[key])
            scores.append(score)
            checks[key] = smoke(dirs[key], mapping, device)
            gc.collect()
            torch.mps.empty_cache()
            print(f"{key}: {len(keys)} predictions, Macro F1 {score['macro_f1']:.6f}, reload passed.", flush=True)
        table = pd.DataFrame(scores)
        table.to_csv(folder / "comparison.csv", index=False)
        check_exports(folder, keys, labels)
        combined = pd.concat([pd.read_csv(baseline / "comparison.csv").assign(experiment="Baseline"),
                              table.assign(experiment="Optimized")], ignore_index=True)
        combined.to_csv(folder / "baseline_comparison.csv", index=False)
        history = pd.DataFrame([{"model": k, **r} for k, rec in records.items() for r in rec["history"]])
        history.to_csv(folder / "training_history.csv", index=False)
        figures(folder, history, matrices, labels)
        write_report(folder, combined, matrices, labels, plan["integration_model"], len(keys))
        c.write_json(folder / "evaluation.json", {"environment": c.environment(), "test_csv_sha256": test_sha,
                     "test_rows": len(keys), "selection_sha256": frozen_sha, "integration_model": plan["integration_model"],
                     "baseline_test_previously_seen": True, "latency": archived["latency"], "reload_checks": checks,
                     "deberta": c.read_json(c.RESULTS / "deberta_v3_small" / "status.json"),
                     "output_sha256": {p.relative_to(folder).as_posix(): c.sha256(p) for p in folder.rglob("*") if p.is_file()}})
        folder.rename(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, help="Extracted cmpe412_transformers directory.")
    args = parser.parse_args()
    c.LOCAL.mkdir(parents=True, exist_ok=True)
    with FileLock(str(c.LOCAL / "final_evaluation.lock")):
        evaluate(args.bundle_root)
