# Controlled follow-up on validation Macro F1

The first two-epoch experiment is the archived reference. Its test scores were known when this additional optimization was proposed. The follow-up targets **0.70 validation Macro F1**. All checkpoint, learning-rate and architecture decisions use the original 525 validation emails. Any subsequent evaluation on the original test split must be identified as a revisit. [Archived comparison](../../results/nlp/final/comparison.md)

## Audit of the first run

| Encoder | Trainable / total parameters | Epoch 1 validation F1 | Epoch 2 validation F1 | Selected epoch | Previously observed test F1 |
|---|---:|---:|---:|---:|---:|
| DistilBERT | 66,957,317 / 66,957,317 | 0.5585 | 0.5869 | 2 | 0.5881 |
| BERT | 109,486,085 / 109,486,085 | 0.5606 | 0.5558 | 1 | 0.5477 |

- **Optimizer and gradient flow.** AdamW covered each trainable tensor exactly once and applied weight decay 0.01 to all parameters, including biases and normalization parameters. Each update set gradients to `None`, computed the model's five-class cross-entropy with integer labels, called `backward()`, then called `optimizer.step()`. Training mode was restored at each epoch and validation ran in evaluation mode with gradients disabled.
- **MPS check.** On a disposable instance of each original pretrained model, a real 16-email training batch produced finite, nonzero gradient norms for all 104 DistilBERT tensors and all 201 BERT tensors. Both the input embeddings and classifier weights changed. The archived bundles passed their saved SHA-256 checks.
- **Schedule and checkpointing.** The first run used a constant learning rate of 2e-5. Both recorded epoch choices match the first maximum of validation Macro F1. BERT's validation loss fell from 1.1275 to 1.0151 in the second epoch while its Macro F1 fell, which accounts for the first-epoch selection. [Archived epoch history](../../results/nlp/final/training_history.csv)

## Protocol fixed before the new runs

| Setting | Archived runs | Primary follow-up |
|---|---|---|
| Initialization | Pinned pretrained checkpoint | Fresh initialization from the same pinned checkpoint for each run |
| Peak learning rate | 2e-5 | 2e-5 |
| Schedule | Constant | Linear warmup for 10% of planned updates, then linear decay to zero at the planned endpoint |
| Epochs | 2 | Up to 5 |
| Early stopping | Disabled | Stop after 2 consecutive epoch evaluations without a strictly higher validation Macro F1 |
| Within-run choice | Highest validation Macro F1, earliest epoch on a tie | Same rule, including when early stopping fires |

Both encoders use the original training split, label mapping, seed 42, batch size 16, maximum 256 tokens, dynamic padding, float32, full fine-tuning and the same AdamW settings. There are 154 optimizer updates per epoch, including the short final batch. The scheduler uses 77 warmup steps out of 770 planned steps. It advances after each optimizer update, including during warmup. If early stopping fires, the run ends at its current point in that fixed schedule. [Scheduler implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/optimization.py#L99-L130) · [PyTorch scheduler semantics](https://docs.pytorch.org/docs/2.9/optim.html#how-to-adjust-learning-rate)

1. Train DistilBERT and then BERT at 2e-5. Complete both primary runs under the same rule.
2. If the best eligible validation score is below 0.70, consider one 3e-5 run on the stronger **primary** architecture. Initialize it from its original pretrained checkpoint and use the same seed, batch order, schedule and stopping rule. Run it only when the measured cost of the primaries plus its projected five-epoch cost with 15% headroom fits within 20 minutes.
3. Select among both archived checkpoints and every completed follow-up checkpoint by unrounded validation Macro F1. An exact tie favors fewer parameters. For the same architecture and score, prefer the baseline, then the primary run, then the higher-rate run. Freeze the selected weights by SHA-256 and report the measured score even if the target is missed.

The archived fit times were 68.7 seconds for DistilBERT and 127.6 seconds for BERT over two epochs. At those rates, five epochs on both take about **8.2 minutes**. A full higher-rate run would bring the estimate to **11.0 minutes** for DistilBERT or **13.5 minutes** for BERT, plus setup and reload time. The budget is an estimate, and early stopping can shorten it. The first comparison changes the epoch limit, schedule and stopping rule together. Only the optional comparison isolates the change in peak learning rate.

## Run and inspect

Run the following command from the repository root on the project Mac.

```bash
caffeinate -i bash src/nlp/run_followup.sh
```

The runner uses the existing project virtual environment and MPS. It reads the archived training manifests for the comparison, and it reads training and validation CSVs for the new fits. Each completed follow-up bundle includes the tokenizer, best weights, epoch history, scheduler update counts and reload check. Repeating the command reuses verified completed runs. An interrupted individual fit restarts from pretrained weights.

| Location | Output |
|---|---|
| `results/nlp/followup/report.md` | Actual target attainment, baseline comparison, higher-rate decision and previously seen test disclosure |
| `results/nlp/followup/validation_comparison.csv` | One row per candidate with validation Macro F1, change from its own baseline and fit time |
| `results/nlp/followup/validation_history.csv` | Epoch-level loss and validation Macro F1, plus update counts and learning rates recorded for the new runs |
| `results/nlp/followup/selection.json` | Frozen winner, model directory, protocol, weight checksum and budget decision |
| `artifacts/nlp/followup/` | Local-only training logs and new model bundles under `primary/` and, if used, `higher_lr/` |

The selected bundle can be loaded with `EmailClassifier` using the repository-relative `model_directory` in the new selection file. The original executed notebook and the two-epoch result and model directories remain the reference for the first experiment.
