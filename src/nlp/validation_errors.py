"""Audit the frozen incumbent's validation errors and train-to-validation lexical overlap."""

from collections import defaultdict
import hashlib
from pathlib import Path
import tempfile

from . import common as c
from .followup import verified_selection
from .inference import EmailClassifier

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

NEAR = 0.85


def normalized(s):
    return " ".join(s.casefold().split())


def analyze(out, selection, train_rows, val_rows, probs, lengths):
    mapping = c.label_mapping()
    labels = sorted(mapping, key=mapping.get)
    ids = np.arange(len(labels))
    y = np.array([r["label_id"] for r in val_rows])
    train_y = np.array([r["label_id"] for r in train_rows])
    pred = probs.argmax(axis=1)
    wrong = pred != y
    scores = c.metrics(y, pred, ids)
    np.testing.assert_allclose(scores["macro_f1"], selection["best_validation_macro_f1"], atol=1e-12, rtol=0)
    cm = confusion_matrix(y, pred, labels=ids)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / "confusion.csv", index_label="true_queue")
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=ids, zero_division=0)
    pd.DataFrame(dict(label=labels, support=support, predicted=cm.sum(axis=0), precision=precision,
                      recall=recall, f1=f1)).to_csv(out / "per_class.csv", index=False)

    # Descriptive lexical similarities. Fit vocabulary and IDF exclusively on training emails.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english", sublinear_tf=True)
    train_x = vec.fit_transform([r["text"] for r in train_rows])
    val_x = vec.transform([r["text"] for r in val_rows])
    means = np.stack([np.asarray(train_x[train_y == i].mean(axis=0)).ravel() for i in ids])
    pd.DataFrame(cosine_similarity(means), index=labels, columns=labels).to_csv(
        out / "train_class_cosines.csv", index_label="training_queue")
    sim = (val_x @ train_x.T).toarray()
    neighbor = sim.argmax(axis=1)
    nearest_sim = sim[np.arange(len(val_rows)), neighbor]
    near = nearest_sim >= NEAR
    near_cross_label = ((sim >= NEAR) & (train_y[None, :] != y[:, None])).any(axis=1)
    by_subject = defaultdict(set)
    for row in train_rows:
        subject = normalized(row["subject"])
        if subject:
            by_subject[subject].add(row["label_id"])
    sort_probs = np.sort(probs, axis=1)
    margin = sort_probs[:, -1] - sort_probs[:, -2]
    missing_subject = np.array([not r["subject"].strip() for r in val_rows])
    def group(mask):
        return {"rows": int(mask.sum()), "errors": int((wrong & mask).sum())}

    rows = pd.DataFrame({
        "validation_row_index": np.arange(len(y)),
        "text_sha256": [hashlib.sha256(r["text"].encode()).hexdigest() for r in val_rows],
        "true_label_id": y, "predicted_label_id": pred, "confidence": probs.max(axis=1), "top_two_margin": margin,
        "wordpiece_tokens": lengths, "missing_subject": missing_subject, "nearest_train_row_index": neighbor,
        "nearest_train_label_id": train_y[neighbor], "nearest_train_cosine": nearest_sim,
    })
    rows.to_csv(out / "validation_rows.csv", index=False)
    summary = {
        "incumbent": selection["model"], "stage": selection["stage"], "epoch": selection["best_epoch"],
        "weight_sha256": selection["weight_sha256"], "validation_sha256": selection["protocol"]["validation_sha256"],
        "training_sha256": selection["protocol"]["train_sha256"], "mapping_sha256": selection["protocol"]["mapping_sha256"],
        "metrics": scores, "rows": len(y), "errors": int(wrong.sum()), "missing_subject": group(missing_subject),
        "over_token_cap": group(lengths > c.MAX_LENGTH), "within_token_cap": group(lengths <= c.MAX_LENGTH),
        "near_train_neighbor": group(near), "near_threshold": NEAR, "near_cross_label": group(near_cross_label),
        "cross_split_exact_overlap": {
            col: len({normalized(r[col]) for r in val_rows} & {normalized(r[col]) for r in train_rows})
            for col in ("text", "body")},
        "distinct_nonempty_train_subjects": len(by_subject),
        "multi_queue_train_subjects": sum(len(v) > 1 for v in by_subject.values()),
        "matching_multi_queue_train_subject": group(np.array([
            len(by_subject.get(normalized(r["subject"]), ())) > 1 for r in val_rows])),
        "median_top_two_margin_correct": float(np.median(margin[~wrong])),
        "median_top_two_margin_wrong": float(np.median(margin[wrong])),
    }
    c.write_json(out / "summary.json", summary)
    return summary


def main():
    out = c.RESULTS / "deberta_v3_small" / "diagnosis"
    selection = verified_selection(c.RESULTS / "followup")
    if out.is_dir():
        old = c.read_json(out / "summary.json")
        if (old["weight_sha256"], old["validation_sha256"]) != (
                selection["weight_sha256"], selection["protocol"]["validation_sha256"]):
            raise ValueError("An analysis of a different incumbent or validation split already exists.")
        return
    device = c.require_mps()
    classifier = EmailClassifier(c.ROOT / selection["model_directory"], device)
    train_rows, val_rows = c.read_split("train"), c.read_split("validation")
    encoded = c.encode(val_rows, classifier.tokenizer)
    _, probs = c.evaluate_batches(classifier.model, c.loader(encoded, classifier.tokenizer), device)
    lengths = np.asarray(classifier.tokenizer([r["text"] for r in val_rows], padding=False, truncation=False,
                                              return_length=True, verbose=False)["length"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "diagnosis"
        stage.mkdir()
        result = analyze(stage, selection, train_rows, val_rows, probs, lengths)
        stage.rename(out)
    print(f"Reproduced validation Macro F1 {result['metrics']['macro_f1']:.6f}; "
          f"{result['errors']} errors on {result['rows']} rows.")


if __name__ == "__main__":
    main()
