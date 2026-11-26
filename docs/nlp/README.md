# CMPE412 Group 9 · Modern NLP and Transformer Models

Batuhan Özçil (125200023) · İstanbul Bilgi University · Instructor Mehmet Mustafa Özalp

DistilBERT is the validation-selected router for the integration workstream. Its 3e-5 checkpoint from epoch 4 reached 0.638794 validation Macro F1 and 0.650644 test Macro F1. BERT's 2e-5 checkpoint from epoch 5 reached 0.606574 on validation and 0.637833 on test. Both scored the same 525 English emails. [Executed final notebook](../../notebooks/transformer_classification.ipynb) · [Final report](../../results/nlp/optimized/report.md)

## Results and provenance

| Architecture | Baseline test Macro F1 | Optimized test Macro F1 | Gain (pp) | Selected run fit (min) | Median MPS latency (ms) |
|---|---:|---:|---:|---:|---:|
| DistilBERT | 0.5881 | 0.6506 | +6.25 | 2.76 | 19.53 |
| BERT | 0.5477 | 0.6378 | +9.01 | 5.39 | 9.47 |

The integration choice was frozen from validation before the optimized test pass. The initial two-epoch test scores were known before further optimization was proposed, so the final evaluation uses a revisited holdout. The 0.70 validation target was missed. The additional DeBERTa-v3-small attempt ended during epoch one with a native MPS out-of-memory error in backpropagation. It produced no validated checkpoint or final score. [Selection and model identities](../../results/nlp/optimized_selection.json) · [Failure record](../../results/nlp/deberta_v3_small/status.json)

| Location | Contents |
|---|---|
| `notebooks/transformer_classification.ipynb` | Final executed CRISP-DM narrative, reproduced metrics, actual figures and integration example |
| `notebooks/transformer_classification_baseline.ipynb` | Original executed two-epoch notebook, preserved byte-for-byte |
| `results/nlp/final/` | Historical two-epoch evaluation and original row-level test outputs |
| `results/nlp/followup/` | Validation-only comparison of all completed candidates and controlled rates |
| `results/nlp/optimized/` | Final four-run comparison, selected-run learning curves, confusion matrices, per-class reports, latency samples, row-level predictions and final reload checks |
| `results/nlp/deberta_v3_small/` | Incumbent validation diagnosis, historical short timings and the incomplete attempt status |
| `results/nlp/bundle_verification.json` | Weight ZIP SHA-256, file count and independent offline CPU inference checks after extraction |
| `src/nlp/` | Historical reproducible training modules for BERT and DistilBERT, evaluation, diagnostics and the inference API |

The original notebooks, input files, historical results and completed checkpoints were checked against pre-handoff SHA-256 values. The executed baseline notebook is retained at its archive path. [Preservation record](../../results/nlp/preservation.json)

The data preparation workstream supplied the fixed `train.csv`, `validation.csv`, `test.csv` and label mapping. The Transformer input is the prepared `text` column. Performance metrics use the five numeric label IDs. The original file and row hashes remain available for aligning classical ML and LLM predictions, including subset evaluations. [Team data documentation](../../data/README.md) · [Validation error analysis](deberta.md)

## Course criteria and responsibilities

| Criterion from the introductory course slides, p. 6 | Evidence for workstream 3 |
|---|---|
| Exploration of AI/ML Techniques and Approaches | Rationale for contextual Transformers vs sparse classical representations, BERT vs DistilBERT, pretrained initialization and controlled optimization |
| Data Acquisition and Project Development | Dataset provenance, fixed balanced stratified splits, training-only token profile, preserved label IDs and predictions aligned to original test rows |
| CRISP-DM Approach and Coding Skills | All six phases in the executed notebook, reproducible Python training and evaluation modules, checkpoint integrity verification and an offline prediction API |
| Presentation Skills and Storytelling | Routing problem, validation-based decision, measured quality/cost trade-offs, per-queue error patterns and explicit interpretation limits |

The team owns the oral presentation. This workstream supplies the notebook, figures and findings for it. Data preparation is attributed to its author. Classical model fitting, generative LLM evaluation and interface development remain separate team deliverables. [Controlled training protocol](followup.md) · [Integration handoff](integration.md)

## Use the final artifacts

The GitHub delivery is a contribution to the existing Group 9 repository. Merge its top-level directories into that repository. The team's existing data and EDA files supply the shared inputs. The two fine-tuned models are distributed separately in `CMPE412_Group9_Transformer_Models.zip`. Extract the archive under `artifacts/nlp/` for offline inference. The directory's ignore file keeps local weights and caches outside source control.

The final notebook reads the exported predictions and recomputes all four metrics. It also runs a live example when extracted or local selected weights are available. It can be re-executed using the pinned project environment.

```bash
.venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/transformer_classification.ipynb
```

The inference-only evaluation entry point verifies an existing final result. In a clean results workspace with the original splits, published historical inputs and the extracted archive, it can regenerate the optimized exports.

```bash
.venv/bin/python -m src.nlp.final_evaluation --bundle-root artifacts/nlp/cmpe412_transformers
```
