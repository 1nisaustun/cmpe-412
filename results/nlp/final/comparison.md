# Fine-tuned encoders for email routing

Both encoders classified the same 525 emails in the supplied test split. Validation Macro F1 selected DistilBERT for integration before test inference.

| Model | Best epoch | Validation Macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| DistilBERT | 2 | 0.5869 | 0.5867 | 0.5926 | 0.5867 | 0.5881 |
| BERT | 1 | 0.5606 | 0.5352 | 0.6025 | 0.5352 | 0.5477 |

| Model | Parameters | Weights (MiB) | Fit time (min) | Median latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| DistilBERT | 66,957,317 | 255.4 | 1.14 | 13.98 | 78.58 |
| BERT | 109,486,085 | 417.7 | 2.13 | 8.19 | 10.82 |

## Quality and cost

The signed difference in test Macro F1 (BERT minus DistilBERT) was -4.04 percentage points. BERT used 1.86 times the fit time and 0.59 times the median per-email latency of DistilBERT. These are paired-split observations from one seed on this device.

Fit time includes both epochs, validation and best-checkpoint writes. The size column counts the serialized weights. Latency covers tokenization, transfer, forward pass and result construction with a resident model on MPS, batch size one, eight warm-ups and the next 64 validation emails.

## Routing errors

- DistilBERT misrouted 217 emails. The most frequent directed confusion (35 emails per pair) was Sales and Pre-Sales → Returns and Exchanges.
- BERT misrouted 244 emails. The most frequent directed confusion (41 emails per pair) was Returns and Exchanges → Sales and Pre-Sales.

Macro metrics give each queue equal weight. Undersampling changes the class priors, and shared wording across templates can persist after exact deduplication. Production traffic and calibration require separate evidence.

To align classical ML or LLM results, use the test CSV hash in `evaluation.json` and the zero-based row index and text hash in each prediction file. Recompute all metrics on the same intersection for a subset comparison.
