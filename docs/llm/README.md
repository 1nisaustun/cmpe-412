# LLM workstream: zero-shot and few-shot email routing

A local open LLM classifies each customer support email into one of the five project queues **without any training**.
Two experiments use the same model and the same 525-email test split as the fine-tuned Transformers:

| Experiment | Prompt |
|---|---|
| `qwen2.5-3b_zero_shot` | Category names and one-line descriptions only |
| `qwen2.5-3b_few_shot` | Same prompt plus 10 labeled train emails (2 per class) |

Model: **Qwen2.5 3B Instruct** (`qwen2.5:3b`, Q4_K_M, served by [Ollama](https://ollama.com)). No API, cost **$0**.

## Model choice (decision log)

The brief asked for `qwen2.5:7b`, switching to `qwen2.5:3b` if one experiment over 525 emails would exceed 90 minutes.
A 20-email speed test on the team's Intel Mac (i7-9750H CPU, 16 GB RAM, no GPU) gave
([`results/llm/speed_test.json`](../../results/llm/speed_test.json)):

| Model | Mode | s / email | Projected 525 emails |
|---|---|---:|---:|
| qwen2.5:7b | zero-shot | 8.67 | 75.9 min |
| qwen2.5:7b | few-shot | 12.57 | **110.0 min (> 90)** |
| qwen2.5:3b | zero-shot | 3.31 | 29.0 min |
| qwen2.5:3b | few-shot | 4.64 | 40.6 min |

**Decision:** the 7B few-shot run exceeded the limit, so both experiments use `qwen2.5:3b`. The 3B projections are under
90 minutes, so the **full 525-row test set** is used and no subset was needed (`test_subset_indices.csv` is not created).

## How to run

```bash
# 1. Install Ollama (https://ollama.com), then:
ollama pull qwen2.5:3b
# 2. Python deps: pandas, scikit-learn, matplotlib (all already in src/nlp/requirements.txt; no new packages).
#    predict() itself uses only the Python standard library.
# 3. From the repository root: both experiments (resumable) + evaluation
bash src/llm/run.sh
```

Each experiment appends every answer to `results/llm/<experiment>/responses.jsonl` immediately. Re-running the command
skips finished rows, so an interrupted run continues where it stopped. `python -m src.llm.evaluate` rebuilds all metrics.
To try another model: `LLM_MODEL=qwen2.5:7b bash src/llm/run.sh`.

## Integration (for the email router)

```python
from src.llm import predict

label_id, label_name = predict("Invoice query\nMy subscription was charged twice.", mode="few_shot")
# -> (1, 'Billing and Payments')
```

- `mode`: `"zero_shot"` or `"few_shot"`. Optional `model=` (default `qwen2.5:3b`, or env `LLM_MODEL`).
- Needs a running Ollama server (`OLLAMA_URL`, default `http://localhost:11434`).
- Returns `(label_id, label_name)`; `(None, "parse_error")` if the model answer is still invalid after one retry.
- No confidence score: in `test_predictions.csv` the `confidence` and `prob_0`..`prob_4` columns are empty.

**In the integration app** (`app/`, Sude's FastAPI/Streamlit system) the adapter
`app/backend/classifiers/llm.py` (`LLMClassifier`, family `llm`) wraps the same code. It is registered in
`app/backend/classifiers/registry.py`, and `app/config/models.yaml` defines two models, `llm_zero_shot` and
`llm_few_shot`. If Ollama is not running or the model is not pulled, both show as `unavailable` in `GET /models` and the
other models keep working. Confidence is `None` (`confidence_type: none`), so the router sends LLM predictions to human
review. The first few-shot request takes ~20 s while Ollama caches the example prefix; later ones take ~3 s.

`test_predictions.csv` uses exactly the same columns and row order as `results/nlp/optimized/*/test_predictions.csv`
(`test_row_index`, `text_sha256` = SHA-256 of the UTF-8 `text`, true/predicted id and name, confidence, probabilities), so
rows can be joined on `test_row_index` + `text_sha256`.

## Prompts

System prompt (both experiments, from `src/llm/classifier.py`):

```text
You are an email router for a company's customer support desk. Read the customer email and assign it to exactly one department.

Departments:
- Technical Support: problems using a product or software: bugs, errors, setup, configuration, integration, data or security issues
- Billing and Payments: invoices, charges, refunds of payments, subscriptions, payment methods, pricing disputes
- Returns and Exchanges: returning, exchanging or replacing a purchased product, damaged or wrong items, return status
- Service Outages and Maintenance: a service, platform or system being down, unavailable or degraded, outages, scheduled maintenance
- Sales and Pre-Sales: questions before buying: product information, features, quotes, licensing, demos, partnerships

Answer only with JSON of the form {"category": "<department name>"} using one of the department names exactly as written.
```

User message: `Email:\n<text>`. Settings: `temperature=0`, `seed=42`, `num_ctx=4096`, and Ollama's `format` parameter set
to a JSON schema whose `category` is an enum of the five names (constrained decoding).

Few-shot: 2 emails per class drawn from **train only** with `random.Random(42)`, interleaved by class, sent as previous
user/assistant turns before the query. The prefix is identical for every email so Ollama reuses its KV cache.

## Results (525 test emails, same rows as the Transformers)

From [`results/llm/comparison.csv`](../../results/llm/comparison.csv); Transformer scores recomputed from
`results/nlp/optimized/*/test_predictions.csv`.

| Method | Accuracy | Macro P | Macro R | **Macro F1** | Parse errors |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B zero-shot | 0.4895 | 0.7028 | 0.4895 | **0.4575** | 0 |
| Qwen2.5-3B few-shot (10 examples) | 0.4114 | 0.7051 | 0.4114 | **0.3794** | 0 |
| DistilBERT fine-tuned (Batuhan) | 0.6438 | 0.6683 | 0.6438 | **0.6506** | – |
| BERT fine-tuned (Batuhan) | 0.6400 | 0.6398 | 0.6400 | **0.6378** | – |

Per-class F1 (zero-shot / few-shot): Technical Support 0.48 / 0.43 · Billing and Payments 0.67 / 0.66 ·
Returns and Exchanges 0.02 / 0.04 · Service Outages 0.63 / 0.37 · Sales and Pre-Sales 0.49 / 0.39.
Per-experiment details: `results/llm/<experiment>/metrics.json`, `classification_report.csv`, `confusion_matrix.png`.

## Time, tokens and cost

| Experiment | Mean s / email | Total | Prompt tokens (total / mean) | Output tokens | Cost |
|---|---:|---:|---:|---:|---:|
| zero-shot | 2.90 | 25.4 min | 136,410 / 260 | 4,949 | $0 |
| few-shot | 3.25 | 28.5 min | 720,735 / 1,373 | 4,625 | $0 |

Token counts are Ollama's `prompt_eval_count` and `eval_count`. CPU only (Intel i7-9750H). The few-shot prompt is 5× longer,
but only ~12% slower because the identical example prefix is cached.

## Error analysis

Full list with examples: [`results/llm/error_analysis.md`](../../results/llm/error_analysis.md).

- **Returns and Exchanges is almost never predicted** (1 of 105 correct zero-shot). Its emails go to Technical Support (61)
  and Sales (39).
- **Technical Support is the catch-all.** Few-shot sends 82 Returns, 70 Outages and 63 Sales emails there.
- **Why:** the dataset labels are only loosely tied to email wording. Only 10% of train emails labeled *Returns and
  Exchanges* mention return/exchange/refund/replace; typical subjects are "Unauthorized Access Attempts on Medical Data"
  or "Requirements for Integrating with Elasticsearch". An LLM routes by meaning, so it sends these to Technical Support.
  Fine-tuned encoders learn the dataset's own label patterns from 2,450 examples, which a 10-example prompt cannot convey.
- **Few-shot hurt** (−7.8 F1 points): random examples from such loosely labeled classes reinforced "technical wording →
  Technical Support" instead of clarifying the boundaries.
- High macro precision (0.70) with low recall: when the model predicts Billing or Outages it is usually right, but it
  rarely uses Returns.

## Limitations

- One small (3B, 4-bit) model on CPU, chosen by the 90-minute rule; the 7B model may score higher but was too slow here.
- One prompt per experiment, not tuned on the validation split; few-shot used 2 examples per class (the lower end of the
  2–3 requested, to keep prompt length and run time low).
- No probabilities or confidence, so no thresholding or calibration as with the Transformers.
- `temperature=0` and `seed=42` make runs repeatable on the same Ollama version and hardware, not bit-identical everywhere.
- The labels' weak link to content (above) penalizes any method that relies on meaning rather than learned patterns.

## Files

| Path | Content |
|---|---|
| `src/llm/classifier.py` | Prompts, Ollama call, parsing, `predict()` |
| `src/llm/run_experiment.py` | Resumable test-set runner |
| `src/llm/evaluate.py` | Metrics, plots, comparison, error analysis |
| `src/llm/run.sh` | Runs everything |
| `results/llm/<experiment>/` | `responses.jsonl` (raw answers, tokens, time), `test_predictions.csv`, `metrics.json`, `classification_report.csv`, `confusion_matrix.png` |
| `results/llm/comparison.csv` | LLM vs Transformers |
| `results/llm/speed_test.json` | Model-selection speed test |
| `notebooks/04_llm_zero_few_shot.ipynb` | CRISP-DM notebook with prompts, sample outputs and results |
