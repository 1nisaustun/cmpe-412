"""Short, disposable MPS fine-tuning and inference timings on training rows."""

import argparse
import gc
import math
import tempfile
from pathlib import Path
from time import perf_counter

from . import common as c
from .inference import reference_probabilities, verify_reload

import numpy as np
import torch

WARMUP = 2
MEASURED = 8


def timed_batches(model, optimizer, dataset, tokenizer, device, training):
    # Recreate the generator so both architectures see the same examples and lengths.
    batches = iter(c.loader(dataset, tokenizer, shuffle_seed=c.SEED))
    seconds, lengths, losses = [], [], []
    model.train(training)
    for step in range(WARMUP + MEASURED):
        torch.mps.synchronize()
        start = perf_counter()
        batch = next(batches)
        if training:
            loss = c.train_step(model, optimizer, batch, device)
        else:
            with torch.inference_mode():
                loss = model(**batch.to(device)).loss
        torch.mps.synchronize()
        elapsed = perf_counter() - start
        losses.append(loss.item())
        if step >= WARMUP:
            seconds.append(elapsed)
            lengths.append(batch["input_ids"].shape[1])
    if not np.isfinite(losses).all():
        raise ValueError("Smoke test produced a non-finite loss.")
    return {"seconds": seconds, "mean_seconds": float(np.mean(seconds)), "padded_lengths": lengths}


def benchmark(key, rows, device):
    c.seed_all()
    model, tokenizer = c.fresh_model(key, device)
    data = c.encode(rows, tokenizer)
    optimizer = c.optimizer_for(model)
    original_head = model.classifier.weight.detach().cpu().clone()
    train = timed_batches(model, optimizer, data, tokenizer, device, True)
    if torch.equal(original_head, model.classifier.weight.detach().cpu()):
        raise ValueError("Smoke training did not update classifier weights.")
    forward = timed_batches(model, optimizer, data, tokenizer, device, False)
    del optimizer
    model.zero_grad(set_to_none=True)
    texts = [r["text"] for r in rows[:3]]
    expected = reference_probabilities(model, tokenizer, texts, device)
    with tempfile.TemporaryDirectory(prefix=f"smoke-{key}-", dir=c.LOCAL) as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        del model
        gc.collect()
        torch.mps.empty_cache()
        reload_check = verify_reload(Path(tmp), texts, expected, c.label_mapping(), device)
    # Forward-only training batches serve as a proxy for validation cost.
    train_steps = math.ceil(len(rows) / c.BATCH_SIZE) * c.EPOCHS
    val_steps = math.ceil(c.SPLIT_SIZES["validation"] / c.BATCH_SIZE) * c.EPOCHS
    minutes = (train["mean_seconds"] * train_steps + forward["mean_seconds"] * val_steps) / 60
    print(f"{key}: {train['mean_seconds']:.3f} s/update, projected {minutes:.1f} min, reload passed.", flush=True)
    return {"checkpoint": c.SPECS[key][0], "revision": c.SPECS[key][1], "train_step": train,
            "forward_step": forward, "projected_minutes": minutes, "train_steps": train_steps,
            "validation_steps": val_steps, "classifier_weights_updated": True, "reload": reload_check}


def main(reuse=False):
    c.LOCAL.mkdir(parents=True, exist_ok=True)
    device = c.require_mps()
    path = c.RESULTS / "benchmark.json"
    if reuse and path.is_file():
        previous = c.read_json(path)
        if (previous["protocol"] == c.protocol() and previous["environment"] == c.environment()
                and previous["warmup_steps_per_mode"] == WARMUP and previous["measured_steps_per_mode"] == MEASURED
                and all(previous["models"][key]["revision"] == spec[1] for key, spec in c.SPECS.items())):
            print("Reusing the matching local MPS benchmark.", flush=True)
            return
    rows = c.read_split("train")
    models = {}
    for key in c.SPECS:
        print(f"Benchmarking {key} on MPS...", flush=True)
        models[key] = benchmark(key, rows, device)
        gc.collect()
        torch.mps.empty_cache()
    if models["bert"]["train_step"]["padded_lengths"] != models["distilbert"]["train_step"]["padded_lengths"]:
        raise ValueError("Timing batches were not aligned.")
    c.write_json(path, {
        "environment": c.environment(), "protocol": c.protocol(), "data_used": "train only for all model calls",
        "warmup_steps_per_mode": WARMUP, "measured_steps_per_mode": MEASURED, "models": models,
        "estimate_excludes": "initialization, tokenization, checkpoint I/O and system/thermal variation",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse measurements on the same setup and protocol.")
    main(parser.parse_args().reuse)
