"""Validation-only follow-up to the archived two-epoch email classification experiment."""

import tempfile
from pathlib import Path

from . import common as c
from .train import checked_manifest, train

from filelock import FileLock
import pandas as pd

MAX_EPOCHS = 5
PATIENCE = 2
TARGET = 0.70
BUDGET_SECONDS = 20 * 60
RATES = {"primary": 2e-5, "higher_lr": 3e-5}
DISCLOSURE = (
    "The two-epoch test results had already been inspected when this additional optimization was proposed. "
    "Every checkpoint, learning-rate and architecture decision in the follow-up uses validation Macro F1. "
    "This run performs no new test evaluation. Any later reuse of the original test set is a revisited holdout."
)


def settings_for(stage):
    settings = c.protocol()
    if stage != "baseline":
        settings.update(epochs=MAX_EPOCHS, learning_rate=RATES[stage], schedule="linear",
                        warmup_ratio=0.10, early_stopping_patience=PATIENCE)
    return settings


def model_directory(stage, key):
    if stage == "baseline":
        return c.MODELS / key
    return c.LOCAL / "followup" / stage / key


def candidate(stage, key):
    directory = model_directory(stage, key)
    settings = settings_for(stage)
    if stage == "baseline":
        record = checked_manifest(key, directory=directory, settings=settings)
    else:
        print(f"\n{stage} / {key} | peak LR {settings['learning_rate']:g} | up to {MAX_EPOCHS} epochs", flush=True)
        record = train(key, directory=directory, settings=settings)
    return dict(record, stage=stage, model_directory=directory.relative_to(c.ROOT).as_posix(),
                manifest_sha256=c.sha256(directory / "training.json"))


def winner(records):
    # Stable order on an exact same-size tie favors baseline, then primary, then higher_lr.
    return max(records, key=lambda r: (r["best_validation_macro_f1"], -r["parameters"]))


def higher_lr_decision(baselines, primaries):
    leader = winner(primaries)
    spent = sum(r["run_wall_seconds"] for r in primaries)
    # Include loading and reload verification. Allow 15% headroom on a full five-epoch retry.
    estimate = leader["run_wall_seconds"] * MAX_EPOCHS / len(leader["history"])
    projected = spent + 1.15 * estimate
    if winner(baselines + primaries)["best_validation_macro_f1"] >= TARGET:
        run, reason = False, "The validation target was already reached."
    elif projected > BUDGET_SECONDS:
        run, reason = False, "The projected total exceeds the 20-minute budget."
    else:
        run, reason = True, "Validation Macro F1 was below 0.70 and the projected total fit within 20 minutes."
    return {"run": run, "reason": reason, "model": leader["model"], "primary_wall_seconds": spent,
            "estimated_optional_seconds": estimate, "projected_total_seconds_with_margin": projected,
            "budget_seconds": BUDGET_SECONDS}


def write_results(folder, records, decision):
    selected = winner(records)
    baselines = {r["model"]: r for r in records if r["stage"] == "baseline"}
    rows, history = [], []
    lines = [
        "# Follow-up experiment for email routing", "", DISCLOSURE + " [Archived evaluation](../final/comparison.md)", "",
        "| Run | Encoder | Peak LR | Epochs run | Best epoch | Validation Macro F1 | Δ vs same baseline (pp) | Fit (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    identities = []
    for r in records:
        stage, key, p = r["stage"], r["model"], r["protocol"]
        f1 = r["best_validation_macro_f1"]
        gain = 100 * (f1 - baselines[key]["best_validation_macro_f1"])
        rows.append({"stage": stage, "model": key, "learning_rate": p["learning_rate"], "schedule": p["schedule"],
                     "warmup_ratio": p.get("warmup_ratio", 0), "patience": p.get("early_stopping_patience"),
                     "max_epochs": p["epochs"], "warmup_steps": r.get("warmup_steps", 0),
                     "epochs_run": len(r["history"]), "best_epoch": r["best_epoch"], "validation_macro_f1": f1,
                     "delta_vs_same_baseline_pp": gain, "fit_seconds": r["fit_wall_seconds"],
                     "stop_reason": r.get("stop_reason", "epoch limit"), "selected": r is selected})
        history.extend({"stage": stage, "model": key, **entry} for entry in r["history"])
        lines.append(f"| {stage} | {key} | {p['learning_rate']:g} | {len(r['history'])} | {r['best_epoch']} "
                     f"| {f1:.6f} | {gain:+.2f} | {r['fit_wall_seconds']/60:.2f} |")
        identities.append({k: r[k] for k in ("stage", "model", "manifest_sha256")})
    target_met = selected["best_validation_macro_f1"] >= TARGET
    gap = selected["best_validation_macro_f1"] - winner(list(baselines.values()))["best_validation_macro_f1"]
    status = "reached" if target_met else "missed"
    extra_seconds = sum(r["run_wall_seconds"] for r in records if r["stage"] != "baseline")
    lines += ["", f"The highest validation Macro F1 was **{selected['best_validation_macro_f1']:.6f}** "
              f"({selected['stage']}, {selected['model']}, epoch {selected['best_epoch']}). "
              f"The selected checkpoint {status} the 0.70 target. The difference from the strongest archived "
              f"validation checkpoint was {100*gap:+.2f} percentage points.", "",
              f"The eligible encoder at 3e-5 was {decision['model']}. {decision['reason']} "
              f"Measured model-run time across the additional experiments was {extra_seconds/60:.2f} minutes.", "",
              "Both encoders started from their pinned original pretrained weights. The primary runs changed "
              "the epoch limit from two to five and introduced 10% linear warmup, linear decay and patience two. "
              "The learning-rate retry, when run, used the same protocol with a peak of 3e-5. "
              "The baseline-to-primary difference reflects the combined changes. Repeated selection on 525 "
              "validation emails can make the winning validation score optimistic.", "",
              f"Load the frozen bundle from `{selected['model_directory']}`. "
              "The model directory contains the tokenizer, class mapping and reload check.", ""]
    pd.DataFrame(rows).to_csv(folder / "validation_comparison.csv", index=False)
    pd.DataFrame(history).to_csv(folder / "validation_history.csv", index=False)
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    selection = {
        "selection_metric": "validation_macro_f1", "target": TARGET, "target_met": target_met,
        "baseline_test_previously_seen": True, "new_test_evaluation": False, "disclosure": DISCLOSURE,
        "stage": selected["stage"], "model": selected["model"], "model_directory": selected["model_directory"],
        "best_epoch": selected["best_epoch"], "best_validation_macro_f1": selected["best_validation_macro_f1"],
        "protocol": selected["protocol"], "checkpoint": selected["checkpoint"], "revision": selected["revision"],
        "weight_sha256": selected["files_sha256"]["model.safetensors"], "higher_lr_decision": decision,
        "candidates": identities, "additional_run_seconds": extra_seconds,
        "report_sha256": {p.name: c.sha256(p) for p in folder.iterdir()},
    }
    c.write_json(folder / "selection.json", selection)
    return selection


def verified_selection(folder):
    selection = c.read_json(folder / "selection.json")
    candidates = []
    for entry in selection["candidates"]:
        stage, key = entry["stage"], entry["model"]
        directory = model_directory(stage, key)
        if c.sha256(directory / "training.json") != entry["manifest_sha256"]:
            raise ValueError(f"Changed candidate manifest for {stage}/{key}.")
        record = checked_manifest(key, directory=directory, settings=settings_for(stage))
        candidates.append(dict(record, stage=stage, model_directory=directory.relative_to(c.ROOT).as_posix()))
    selected = winner(candidates)
    for field in ("stage", "model", "model_directory", "best_epoch", "best_validation_macro_f1", "protocol"):
        if selection[field] != selected[field]:
            raise ValueError(f"Frozen {field} differs from the validation-selected checkpoint.")
    if selection["weight_sha256"] != selected["files_sha256"]["model.safetensors"]:
        raise ValueError("Frozen weights differ from the validation-selected checkpoint.")
    for name, digest in selection["report_sha256"].items():
        if c.sha256(folder / name) != digest:
            raise ValueError(f"Changed follow-up report file: {name}")
    return selection


def main():
    c.require_mps()
    local = c.LOCAL / "followup"
    local.mkdir(parents=True, exist_ok=True)
    result_dir = c.RESULTS / "followup"
    with FileLock(str(local / "run.lock")):
        if result_dir.exists():
            selection = verified_selection(result_dir)
        else:
            baselines = [candidate("baseline", key) for key in c.SPECS]
            primaries = [candidate("primary", key) for key in c.SPECS]
            decision = higher_lr_decision(baselines, primaries)
            print(f"3e-5 decision: {decision['reason']}", flush=True)
            records = baselines + primaries
            if decision["run"]:
                records.append(candidate("higher_lr", decision["model"]))
            c.RESULTS.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".followup-", dir=c.RESULTS) as tmp:
                staged = Path(tmp) / "followup"
                staged.mkdir()
                selection = write_results(staged, records, decision)
                staged.rename(result_dir)
    print(f"Frozen validation selection: {selection['stage']}/{selection['model']}, "
          f"epoch {selection['best_epoch']}, Macro F1 {selection['best_validation_macro_f1']:.6f}.\n"
          f"Report: {result_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
