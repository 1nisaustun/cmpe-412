"""Check the supplied splits and profile token lengths on training emails only."""

from collections import Counter

from . import common as c

import numpy as np
import torch
from transformers import AutoTokenizer


def normalize(text):
    return " ".join(text.casefold().split())


def main():
    device = c.require_mps()
    x = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)
    (x @ x.T).sum().backward()
    torch.mps.synchronize()
    torch.testing.assert_close(x.grad.cpu(), torch.tensor([[2.0, 4.0]]))
    mapping = c.label_mapping()
    splits, overlaps, seen = {}, {}, {}
    for split, size in c.SPLIT_SIZES.items():
        rows = c.read_split(split)
        counts = Counter(row["label_id"] for row in rows)
        if counts != {i: size // len(mapping) for i in mapping.values()}:
            raise ValueError(f"Unexpected class distribution in {split}: {counts}")
        if any(not r["text"].strip() or mapping[r["label"]] != r["label_id"]
               or r["text"] != (r["subject"] + "\n" + r["body"]).strip() for r in rows):
            raise ValueError(f"Invalid text or label in {split}.")
        keys = {col: {normalize(r[col]) for r in rows} for col in ("text", "body")}
        splits[split] = {"rows": len(rows), "class_counts": dict(sorted(counts.items())),
                         "sha256": c.sha256(c.DATA / f"{split}.csv"),
                         "duplicate_counts": {col: len(rows) - len(values) for col, values in keys.items()}}
        for other, other_keys in seen.items():
            overlaps[f"{other} / {split}"] = {col: len(values & other_keys[col]) for col, values in keys.items()}
        seen[split] = keys
    train_texts = [r["text"] for r in c.read_split("train")]
    lengths_by_model = {}
    for key in c.SPECS:
        tokenizer = AutoTokenizer.from_pretrained(c.pretrained_dir(key, weights=False), local_files_only=True)
        lengths_by_model[key] = tokenizer(train_texts, truncation=False, padding=False, return_length=True,
                                          verbose=False)["length"]
    np.testing.assert_array_equal(lengths_by_model["bert"], lengths_by_model["distilbert"])
    lengths = np.array(lengths_by_model["bert"])
    profile = {"includes_special_tokens": True, "shared_lengths_verified": True,
               "percentiles": {str(i): float(np.percentile(lengths, i)) for i in (0, 50, 90, 95, 99, 100)},
               "emails_truncated_at": {str(n): int((lengths > n).sum()) for n in (128, 160, 192, 256)},
               "selected_max_length": c.MAX_LENGTH}
    result = {"environment": c.environment(), "mps_gradient": x.grad.cpu().tolist(), "label_to_id": mapping,
              "splits": splits, "normalized_cross_split_overlaps": overlaps, "train_token_lengths": profile}
    c.write_json(c.RESULTS / "audit.json", result)
    print(f"Verified MPS and {sum(c.SPLIT_SIZES.values())} rows. Training token profile: {profile}")


if __name__ == "__main__":
    main()
