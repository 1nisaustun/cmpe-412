"""Fine-tune one encoder on the fixed training split, selecting by validation Macro F1."""

import argparse
import gc
import math
import tempfile
from pathlib import Path
from time import perf_counter

from . import common as c
from .inference import reference_probabilities, verify_reload

from filelock import FileLock
import torch
from transformers import get_linear_schedule_with_warmup


def checked_manifest(key, *, directory=None, settings=None):
    directory = c.MODELS / key if directory is None else directory
    settings = c.protocol() if settings is None else settings
    path = directory / "training.json"
    if not path.is_file():
        raise FileNotFoundError(f"Complete training for {key} first. Missing {path}")
    record = c.read_json(path)
    repo, revision = c.model_source(key)
    if (record["model"], record["checkpoint"], record["revision"], record["protocol"]) != (
            key, repo, revision, settings):
        raise ValueError(f"{key} was trained under a different protocol or split.")
    history = record["history"]
    n = len(history)
    if not 1 <= n <= settings["epochs"] or [row["epoch"] for row in history] != list(range(1, n + 1)):
        raise ValueError(f"Incomplete epoch history for {key}.")
    patience = settings.get("early_stopping_patience")
    expected_length = settings["epochs"]
    if patience:
        running_best = history[0]
        for row in history:
            if row["validation_macro_f1"] > running_best["validation_macro_f1"]:
                running_best = row
            if row["epoch"] - running_best["epoch"] >= patience:
                expected_length = row["epoch"]
                break
    if n != expected_length:
        raise ValueError(f"Epoch history for {key} disagrees with its stopping rule.")
    best = max(history, key=lambda row: row["validation_macro_f1"])
    if (best["epoch"], best["validation_macro_f1"]) != (record["best_epoch"], record["best_validation_macro_f1"]):
        raise ValueError(f"Checkpoint selection differs from the recorded validation history for {key}.")
    for name, expected in record["files_sha256"].items():
        if c.sha256(directory / name) != expected:
            raise ValueError(f"Changed file in exported {key} checkpoint: {name}")
    return record


def train_epoch(model, tokenizer, data, optimizer, device, epoch, *, scheduler=None):
    model.train()
    batches = c.loader(data, tokenizer, shuffle_seed=c.SEED + epoch - 1)
    torch.mps.synchronize()
    start = perf_counter()
    total_loss = torch.zeros((), device=device)
    seen = 0
    for step, batch in enumerate(batches, 1):
        count = len(batch["labels"])
        total_loss += c.train_step(model, optimizer, batch, device) * count
        if scheduler is not None:
            scheduler.step()
        seen += count
        if step % 25 == 0 or step == len(batches):
            print(f"  epoch {epoch} | update {step}/{len(batches)} | mean loss {total_loss.item()/seen:.4f}",
                  flush=True)
    torch.mps.synchronize()
    loss = total_loss.item() / seen
    if not math.isfinite(loss):
        raise ValueError("Non-finite training loss.")
    return loss, perf_counter() - start


def fit(key, best_dir, *, settings=None):
    settings = c.protocol() if settings is None else settings
    device = c.require_mps()
    c.seed_all()
    train_rows, val_rows = c.read_split("train"), c.read_split("validation")
    model, tokenizer = c.fresh_model(key, device)
    train_data, val_data = c.encode(train_rows, tokenizer), c.encode(val_rows, tokenizer)
    val_batches = c.loader(val_data, tokenizer)
    val_labels = [r["label_id"] for r in val_rows]
    mapping = c.label_mapping()
    optimizer = c.optimizer_for(model, settings["learning_rate"])
    epochs = settings["epochs"]
    patience = settings.get("early_stopping_patience")
    steps_per_epoch = math.ceil(len(train_data) / c.BATCH_SIZE)
    total_steps = steps_per_epoch * epochs
    scheduler = None
    if settings["schedule"] == "linear":
        warmup_steps = math.ceil(settings["warmup_ratio"] * total_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    elif settings["schedule"] != "constant":
        raise ValueError(f"Unknown learning rate schedule: {settings['schedule']}")
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reference_texts = [r["text"] for r in train_rows[:3]]
    best_f1, best_epoch, expected = -1.0, None, None
    history = []
    torch.mps.synchronize()
    fit_start = perf_counter()
    stop_reason = "epoch limit"
    for epoch in range(1, epochs + 1):
        start_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_seconds = train_epoch(model, tokenizer, train_data, optimizer, device, epoch,
                                                scheduler=scheduler)
        val_start = perf_counter()
        val_loss, val_probs = c.evaluate_batches(model, val_batches, device)
        scores = c.metrics(val_labels, val_probs.argmax(1), sorted(mapping.values()))
        val_seconds = perf_counter() - val_start
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "validation_macro_f1": scores["macro_f1"], "train_seconds": train_seconds,
                        "validation_seconds": val_seconds})
        if scheduler is not None:
            if scheduler.last_epoch != epoch * steps_per_epoch:
                raise RuntimeError("Scheduler updates do not match the optimizer step count.")
            history[-1].update(optimizer_steps=scheduler.last_epoch, lr_first_update=start_lr,
                               lr_next_update=optimizer.param_groups[0]["lr"])
        print(f"{key} epoch {epoch}: validation loss {val_loss:.4f}, macro F1 {scores['macro_f1']:.4f}",
              flush=True)
        if scores["macro_f1"] > best_f1:
            best_f1, best_epoch = scores["macro_f1"], epoch
            expected = reference_probabilities(model, tokenizer, reference_texts, device)
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
        if patience and epoch - best_epoch >= patience:
            stop_reason = "validation patience"
            print(f"Stopping at epoch {epoch} after {patience} validations without improvement.", flush=True)
            break
    torch.mps.synchronize()
    fit_seconds = perf_counter() - fit_start
    del model, optimizer, scheduler
    gc.collect()
    torch.mps.empty_cache()
    reload_check = verify_reload(best_dir, reference_texts, expected, mapping, device)
    repo, revision = c.model_source(key)
    record = {
        "model": key, "checkpoint": repo, "revision": revision, "protocol": settings,
        "environment": c.environment(), "history": history,
        "best_epoch": best_epoch, "best_validation_macro_f1": best_f1, "fit_wall_seconds": fit_seconds,
        "parameters": params, "trainable_parameters": trainable,
        "weight_bytes": (best_dir / "model.safetensors").stat().st_size,
        "reload": reload_check, "files_sha256": {p.name: c.sha256(p) for p in best_dir.iterdir() if p.is_file()},
    }
    if settings["schedule"] == "linear":
        record.update(stop_reason=stop_reason, warmup_steps=warmup_steps, planned_steps=total_steps,
                      steps_per_epoch=steps_per_epoch, completed_steps=history[-1]["optimizer_steps"])
    return record


def train(key, *, directory=None, settings=None):
    lock = c.LOCAL / f"train-{key}.lock" if directory is None else directory.parent / f".{directory.name}.lock"
    directory = c.MODELS / key if directory is None else directory
    settings = c.protocol() if settings is None else settings
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock)):
        if directory.exists():
            record = checked_manifest(key, directory=directory, settings=settings)
            print(f"Reusing completed, verified {key} checkpoint.", flush=True)
            return record
        with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
            best_dir = Path(temporary) / "best"
            start = perf_counter()
            record = fit(key, best_dir, settings=settings)
            if settings["schedule"] == "linear":
                record["run_wall_seconds"] = perf_counter() - start
            c.write_json(best_dir / "training.json", record)
            best_dir.rename(directory)
        print(f"{key} saved at {directory} (selected epoch {record['best_epoch']}).", flush=True)
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(c.SPECS))
    train(parser.parse_args().model)
