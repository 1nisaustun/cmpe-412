# Follow-up experiment for email routing

The two-epoch test results had already been inspected when this additional optimization was proposed. Every checkpoint, learning-rate and architecture decision in the follow-up uses validation Macro F1. This run performs no new test evaluation. Any later reuse of the original test set is a revisited holdout. [Archived evaluation](../final/comparison.md)

| Run | Encoder | Peak LR | Epochs run | Best epoch | Validation Macro F1 | Δ vs same baseline (pp) | Fit (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | distilbert | 2e-05 | 2 | 2 | 0.586900 | +0.00 | 1.14 |
| baseline | bert | 2e-05 | 2 | 1 | 0.560558 | +0.00 | 2.13 |
| primary | distilbert | 2e-05 | 5 | 5 | 0.622043 | +3.51 | 2.75 |
| primary | bert | 2e-05 | 5 | 5 | 0.606574 | +4.60 | 5.39 |
| higher_lr | distilbert | 3e-05 | 5 | 4 | 0.638794 | +5.19 | 2.76 |

The highest validation Macro F1 was **0.638794** (higher_lr, distilbert, epoch 4). The selected checkpoint missed the 0.70 target. The difference from the strongest archived validation checkpoint was +5.19 percentage points.

The eligible encoder at 3e-5 was distilbert. Validation Macro F1 was below 0.70 and the projected total fit within 20 minutes. Measured model-run time across the additional experiments was 10.95 minutes.

Both encoders started from their pinned original pretrained weights. The primary runs changed the epoch limit from two to five and introduced 10% linear warmup, linear decay and patience two. The learning-rate retry, when run, used the same protocol with a peak of 3e-5. The baseline-to-primary difference reflects the combined changes. Repeated selection on 525 validation emails can make the winning validation score optimistic.

Load the frozen bundle from `artifacts/nlp/followup/higher_lr/distilbert`. The model directory contains the tokenizer, class mapping and reload check.
