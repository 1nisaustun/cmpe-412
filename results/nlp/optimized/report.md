# Final Transformer evaluation

Validation Macro F1 selected DistilBERT for integration. Both frozen encoders classified the same 525 held-out emails in their original order. The two-epoch test results were already known when further optimization was proposed. The final test is a revisited holdout, and the validation-selected checkpoint identities were fixed before this scoring pass.

| Run | Encoder | Selected epoch | Validation Macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | DistilBERT | 2 | 0.5869 | 0.5867 | 0.5926 | 0.5867 | 0.5881 |
| Baseline | BERT | 1 | 0.5606 | 0.5352 | 0.6025 | 0.5352 | 0.5477 |
| Optimized | DistilBERT | 4 | 0.6388 | 0.6438 | 0.6683 | 0.6438 | 0.6506 |
| Optimized | BERT | 5 | 0.6066 | 0.6400 | 0.6398 | 0.6400 | 0.6378 |

| Run | Encoder | Fit (min) | Single-email median (ms) | p95 (ms) | Weight size (MiB) |
|---|---|---:|---:|---:|---:|
| Baseline | DistilBERT | 1.14 | 13.98 | 78.58 | 255.4 |
| Baseline | BERT | 2.13 | 8.19 | 10.82 | 417.7 |
| Optimized | DistilBERT | 2.76 | 19.53 | 35.16 | 255.4 |
| Optimized | BERT | 5.39 | 9.47 | 12.66 | 417.7 |

Fit time comes from the original training logs, including validation and checkpoint writes. Latency includes tokenization and prediction with one resident model on MPS, batch size one, eight validation warm-ups and the next 64 validation emails. Baseline latency was measured in the earlier session.

- DistilBERT changed by +6.25 test Macro F1 percentage points. It misrouted 187 emails. The largest directed confusion was Sales and Pre-Sales → Returns and Exchanges (27 per pair).
- BERT changed by +9.01 test Macro F1 percentage points. It misrouted 189 emails. The largest directed confusion was Sales and Pre-Sales → Returns and Exchanges (24 per pair).

## Scope and limitations

The balanced English split and one training seed limit generalization to live traffic. Queue meanings and wording overlap. Softmax confidence is uncalibrated. The 0.70 validation target was missed. Classical and LLM results belong to the respective workstreams. For a later subset comparison, align on the test CSV hash, row index and text hash before recomputing metrics.

DeBERTa-v3-small stopped during the first training epoch when the MPS backward pass ran out of memory. The run produced no completed epoch or validated checkpoint. It has no final performance score.
