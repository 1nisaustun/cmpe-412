"""Shared data contract and fine-tuning protocol for the two email classifiers."""

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
LOCAL = ROOT / "artifacts" / "nlp"
MODELS = LOCAL / "models"
RESULTS = ROOT / "results" / "nlp"
os.environ.setdefault("HF_HOME", str(LOCAL / "hf-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / "matplotlib"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

SPECS = {
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    "bert": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
}
DEBERTA = "deberta-v3-small"
DEBERTA_SOURCE = ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012")
DEBERTA_WEIGHTS_SHA256 = "d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9"
SEED = 42
EPOCHS = 2
BATCH_SIZE = 16
MAX_LENGTH = 256
LR = 2e-5
WEIGHT_DECAY = 0.01
SPLIT_SIZES = {"train": 2450, "validation": 525, "test": 525}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_split(split):
    with (DATA / f"{split}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label_id"] = int(row["label_id"])
    return rows


def label_mapping():
    mapping = read_json(DATA / "label_mapping.json")
    if sorted(mapping.values()) != list(range(5)):
        raise ValueError("Expected five contiguous class IDs in label_mapping.json.")
    return mapping


def protocol():
    return {
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
        "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW",
        "schedule": "constant", "padding": "longest in batch", "precision": "float32",
        "trainable_layers": "all", "selection": "highest validation macro_f1; earliest epoch on a tie",
        "train_sha256": sha256(DATA / "train.csv"), "validation_sha256": sha256(DATA / "validation.csv"),
        "mapping_sha256": sha256(DATA / "label_mapping.json"),
    }


def require_mps():
    if not torch.backends.mps.is_available():
        raise RuntimeError("The experiment requires Apple MPS. Check the arm64 Python and PyTorch build.")
    return torch.device("mps")


def environment():
    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "unified_memory_gib": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30,
        "device": "mps", "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)


def model_source(key):
    # The two-encoder studies iterate SPECS and retain their original candidate set.
    return DEBERTA_SOURCE if key == DEBERTA else SPECS[key]


def pretrained_dir(key, weights=True):
    repo, revision = model_source(key)
    path = LOCAL / "pretrained" / key / revision
    files = ["config.json", "tokenizer_config.json"]
    files += ["spm.model"] if key == DEBERTA else ["tokenizer.json", "vocab.txt"]
    if weights:
        files.append("pytorch_model.bin" if key == DEBERTA else "model.safetensors")
    if not all((path / name).is_file() for name in files):
        snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=path)
    if key == DEBERTA and weights and sha256(path / "pytorch_model.bin") != DEBERTA_WEIGHTS_SHA256:
        raise ValueError("DeBERTa pretrained weights differ from the pinned Microsoft checkpoint.")
    return path


def fresh_model(key, device):
    path = pretrained_dir(key)
    mapping = label_mapping()
    deberta = key == DEBERTA
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=not deberta)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=not deberta, weights_only=True, label2id=mapping,
        id2label={i: name for name, i in mapping.items()}, attn_implementation="eager" if deberta else "sdpa",
        output_loading_info=True,
    )
    if deberta and (info["mismatched_keys"] or any(k.startswith("deberta.") for k in info["missing_keys"])):
        raise ValueError("The pretrained DeBERTa encoder did not load completely.")
    model.config.email_max_length = MAX_LENGTH
    return model.to(device), tokenizer


def encode(rows, tokenizer):
    tokens = tokenizer([r["text"] for r in rows], max_length=MAX_LENGTH, truncation=True, padding=False)
    return [{**{k: v[i] for k, v in tokens.items()}, "labels": r["label_id"]} for i, r in enumerate(rows)]


def loader(encoded, tokenizer, shuffle_seed=None):
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    return DataLoader(
        encoded, batch_size=BATCH_SIZE, shuffle=shuffle_seed is not None, generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer), num_workers=0, drop_last=False,
    )


def optimizer_for(model, learning_rate=LR):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)


def train_step(model, optimizer, batch, device):
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch.to(device)).loss
    loss.backward()
    optimizer.step()
    return loss.detach()


@torch.inference_mode()
def evaluate_batches(model, batches, device):
    model.eval()
    losses, probs = [], []
    for batch in batches:
        output = model(**batch.to(device))
        losses.append(output.loss * len(batch["labels"]))
        probs.append(output.logits.softmax(dim=-1))
    probabilities = torch.cat(probs).cpu().numpy()
    loss = torch.stack(losses).sum().item() / len(probabilities)
    if not np.isfinite(loss) or not np.isfinite(probabilities).all():
        raise ValueError("Non-finite evaluation output.")
    return loss, probabilities


def metrics(y_true, y_pred, ids):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average="macro", zero_division=0,
    )
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), macro_precision=float(p),
                macro_recall=float(r), macro_f1=float(f))
