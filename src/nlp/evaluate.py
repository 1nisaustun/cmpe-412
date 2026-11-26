"""Freeze both validation-selected checkpoints, score a shared test split and export results."""

import gc
import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

from . import common as c
from .inference import EmailClassifier
from .reporting import write_comparison
from .train import checked_manifest

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch


def freeze(records):
    chosen = max(records, key=lambda key: (records[key]["best_validation_macro_f1"], -records[key]["parameters"]))
    plan = {
        "protocol": c.protocol(), "integration_model": chosen,
        "integration_selection": "highest validation Macro F1; fewer parameters on a tie",
        "models": {key: {field: r[field] for field in ("checkpoint", "revision", "best_epoch",
                                                       "best_validation_macro_f1", "files_sha256")}
                   for key, r in records.items()},
    }
    path = c.RESULTS / "frozen_selection.json"
    if path.exists() and c.read_json(path) != plan:
        raise ValueError("A different selection is already frozen for these results.")
    c.write_json(path, plan)
    return plan


def measure_latency(classifier, val_rows):
    if len(val_rows) < 72:
        raise ValueError("Latency measurement requires the first 72 validation emails.")
    for r in val_rows[:8]:
        classifier.predict(r["text"])
    times = []
    for i in range(8, 72):
        torch.mps.synchronize()
        start = perf_counter()
        classifier.predict(val_rows[i]["text"])
        torch.mps.synchronize()
        times.append((perf_counter() - start) * 1000)
    return np.array(times)


def score_model(key, folder, record, test_rows, val_rows, labels, row_keys, device, *, model_dir=None):
    out = folder / key
    out.mkdir()
    classifier = EmailClassifier(c.MODELS / key if model_dir is None else model_dir, device)
    if classifier.labels != labels:
        raise ValueError("Checkpoint label order differs from the supplied label mapping.")
    batches = c.loader(c.encode(test_rows, classifier.tokenizer), classifier.tokenizer)
    test_loss, probs = c.evaluate_batches(classifier.model, batches, device)
    true = row_keys.true_label_id.to_numpy()
    pred = probs.argmax(axis=1)
    ids = list(range(len(labels)))
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
    if probs.shape != (len(test_rows), len(labels)):
        raise ValueError("Unexpected output dimensions.")
    predictions = row_keys.assign(predicted_label_id=pred, predicted_label=[labels[i] for i in pred],
                                  confidence=probs.max(axis=1))
    for i in ids:
        predictions[f"prob_{i}"] = probs[:, i]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    p, r, f, support = precision_recall_fscore_support(true, pred, labels=ids, zero_division=0)
    pd.DataFrame({"label_id": ids, "label": labels, "precision": p, "recall": r, "f1": f,
                  "support": support}).to_csv(out / "classification_report.csv", index=False)
    matrix = confusion_matrix(true, pred, labels=ids)
    cm = pd.DataFrame(matrix, index=labels, columns=labels)
    cm.to_csv(out / "confusion_matrix.csv", index_label="true_label")
    times = measure_latency(classifier, val_rows)
    pd.DataFrame({"validation_row_index": range(8, 72), "latency_ms": times}).to_csv(out / "latency.csv", index=False)
    result = {
        "model": key, "best_epoch": record["best_epoch"], "best_validation_macro_f1": record["best_validation_macro_f1"],
        **c.metrics(true, pred, ids), "test_loss": test_loss, "test_rows": len(true),
        "fit_wall_seconds": record["fit_wall_seconds"], "train_seconds": sum(e["train_seconds"] for e in record["history"]),
        "latency_median_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)),
        "parameters": record["parameters"], "trainable_parameters": record["trainable_parameters"],
        "weight_mib": record["weight_bytes"] / 2**20,
    }
    return result, matrix


def check_exports(folder, row_keys, labels):
    """Recalculate the headline metrics and confusion counts from the ordered CSVs."""
    comparison = pd.read_csv(folder / "comparison.csv").set_index("model")
    ids = list(range(len(labels)))
    for key in c.SPECS:
        out = folder / key
        df = pd.read_csv(out / "test_predictions.csv")
        pd.testing.assert_frame_equal(df[row_keys.columns], row_keys)
        pred = df.predicted_label_id.to_numpy()
        probs = df[[f"prob_{i}" for i in ids]].to_numpy()
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(pred, probs.argmax(axis=1))
        np.testing.assert_array_equal(df.predicted_label, [labels[i] for i in pred])
        np.testing.assert_allclose(df.confidence, probs.max(axis=1), atol=1e-7)
        scores = c.metrics(df.true_label_id, pred, ids)
        np.testing.assert_allclose(comparison.loc[key, list(scores)].to_numpy(dtype=float), list(scores.values()))
        matrix = pd.read_csv(out / "confusion_matrix.csv", index_col=0)
        np.testing.assert_array_equal(matrix.loc[labels, labels], confusion_matrix(df.true_label_id, pred, labels=ids))
        report = pd.read_csv(out / "classification_report.csv")
        np.testing.assert_array_equal(report.support, matrix.sum(axis=1))


def evaluate():
    device = c.require_mps()
    # Finish both selections and persist their identities before opening test.csv.
    records = {key: checked_manifest(key) for key in c.SPECS}
    plan = freeze(records)
    frozen_sha = c.sha256(c.RESULTS / "frozen_selection.json")
    test_sha = c.sha256(c.DATA / "test.csv")
    audit = c.read_json(c.RESULTS / "audit.json")
    if audit["splits"]["test"]["sha256"] != test_sha:
        raise ValueError("The test CSV differs from the audited split.")
    final = c.RESULTS / "final"
    if final.exists():
        previous = c.read_json(final / "evaluation.json")
        if (previous["frozen_selection_sha256"], previous["test_csv_sha256"]) != (frozen_sha, test_sha):
            raise ValueError("Existing evaluation belongs to different data or checkpoints.")
        for name, expected in previous["output_sha256"].items():
            if c.sha256(final / name) != expected:
                raise ValueError(f"Final output changed: {name}")
        print(f"Verified existing evaluation in {final}.")
        return
    test_rows, val_rows = c.read_split("test"), c.read_split("validation")
    if len(test_rows) != c.SPLIT_SIZES["test"]:
        raise ValueError("Incomplete test split.")
    mapping = c.label_mapping()
    labels = sorted(mapping, key=mapping.get)
    row_keys = pd.DataFrame({
        "test_row_index": range(len(test_rows)),
        "text_sha256": [hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in test_rows],
        "true_label_id": [r["label_id"] for r in test_rows], "true_label": [r["label"] for r in test_rows],
    })
    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=c.RESULTS) as tmp:
        folder = Path(tmp) / "final"
        folder.mkdir()
        results, matrices = [], {}
        for key, record in records.items():
            result, matrices[key] = score_model(key, folder, record, test_rows, val_rows, labels, row_keys, device)
            results.append(result)
            gc.collect()
            torch.mps.empty_cache()
        table = pd.DataFrame(results)
        table.to_csv(folder / "comparison.csv", index=False)
        check_exports(folder, row_keys, labels)
        write_comparison(folder, table, records, matrices, labels, plan, len(test_rows))
        c.write_json(folder / "evaluation.json", {
            "environment": c.environment(), "test_csv_sha256": test_sha, "test_rows": len(test_rows),
            "frozen_selection_sha256": frozen_sha, "integration_model": plan["integration_model"],
            "reload_checks": {k: r["reload"] for k, r in records.items()},
            "latency": {"split": "validation", "warmup_rows": [0, 7], "measured_rows_inclusive": [8, 71],
                        "batch_size": 1, "includes": "tokenization through returned prediction; synchronized MPS"},
            "output_sha256": {p.relative_to(folder).as_posix(): c.sha256(p) for p in folder.rglob("*") if p.is_file()},
        })
        folder.rename(final)
    print(f"Verified {len(test_rows)} ordered predictions per model. Results: {final}", flush=True)


if __name__ == "__main__":
    c.LOCAL.mkdir(parents=True, exist_ok=True)
    with FileLock(str(c.LOCAL / "evaluate.lock")):
        evaluate()
