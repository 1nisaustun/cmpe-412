# Intelligent Customer Support Email Router (integration app)

CMPE412 Group 9 · Workstream 5 (system integration) · CRISP-DM **Deployment** phase

The app takes an incoming customer support email, classifies it into one of five
categories with the team's models, routes it to a support department, and sends
uncertain predictions to a human reviewer.

```
Email (subject + body)
   │
   ▼
FastAPI backend ── preprocessing (Person 1's rule: subject + "\n" + body)
   │
   ├─ Model registry (app/config/models.yaml)
   │     ├─ Linear SVM, Logistic Regression,
   │     │  Random Forest, Naive Bayes  Person 2 (models/ml/*.joblib)
   │     ├─ DistilBERT, BERT ........ Person 3 (src/nlp/inference.py)
   │     └─ Qwen2.5-3B zero/few-shot  Person 4 (src/llm/classifier.py, needs Ollama)
   │
   ├─ Routing (app/config/routing.yaml): category → department, queue, SLA
   └─ Human-in-the-Loop: confidence < 0.70 or no confidence → review queue (SQLite)
   │
   ▼
Streamlit UI: Classify Email · Model Comparison · Dashboard · Review Queue
```

Every model is wrapped in a small *adapter* with one shared interface
(`app/backend/classifiers/base.py`). The rest of the system only talks to that
interface, so teammates' code is reused unchanged and a model that cannot load
(missing weights, Ollama not running) is shown as *unavailable* while the
others keep working.

## Setup (Windows, once)

Run from the repository root (`cmpe-412`) in a VS Code terminal:

```powershell
py -3 -m venv .venv
```
```powershell
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
```

**Transformer weights** (Person 3) are not in git. Get
`CMPE412_Group9_Transformer_Models.zip` from Person 3 (link in the team channel)
and extract it so that this folder exists:
`artifacts\nlp\cmpe412_transformers\` (containing `selection.json`, `distilbert\`, `bert\`).

**LLM models** (Person 4, optional): install [Ollama](https://ollama.com), then
`ollama pull qwen2.5:3b`. Without Ollama the two LLM models are listed as
unavailable; their test-set results still appear on the Dashboard.

## Run

Double-click `app\run_app.bat`, or run it from the repository root:

```powershell
app\run_app.bat
```

It opens two windows (API on port 8000, UI on port 8501) and the browser at
http://localhost:8501. Close both windows to stop. Manual start, in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --port 8000
```
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/frontend/streamlit_app.py
```

Interactive API documentation: http://127.0.0.1:8000/docs

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest app -v
```

The tests check, among other things, that the Dashboard's numbers equal each
workstream's published results (Persons 2, 3 and 4), that both Transformers
reproduce Person 3's reference confidences, that the four classical models
reproduce Person 2's 525 exported test predictions through the app's own
prediction path, and the full review workflow. Tests that need the
Transformer weights are skipped when they are missing. Tests use a temporary
review database.

## Pages

| Page | What it shows |
|---|---|
| Classify Email | One email, one model: category, confidence, inference time, department, review decision |
| Model Comparison | One email, several models side by side; warns when models disagree or agree with low confidence |
| Dashboard | Test-set accuracy, macro precision/recall/F1, confusion matrices, per-class results, reported and live-measured latency |
| Review Queue | Uncertain emails waiting for a human; approve or correct the category; reviewed history |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, models ready, threshold, category list |
| GET | `/models` | Configured models with status (`ready` / `unavailable` + reason) |
| POST | `/classify` | `{subject, body, model_key?}` → prediction, routing, `review_id` if sent to review |
| POST | `/compare` | `{subject, body, model_keys?}` → one result per model, agreement (opens no tickets) |
| GET | `/metrics` | Test-set metrics per model from `test_predictions.csv` |
| POST | `/benchmark` | `{model_keys?, samples}` → latency on this machine (8 warm-up + N validation emails) |
| GET | `/reviews` | Review tickets (`?status=pending\|approved\|corrected`) and counts |
| GET / POST | `/reviews/{id}` | Read a ticket / `{action: approve\|correct, final_category?, note?}` |

Prediction format shared by all models:

```json
{"model_key": "distilbert", "model_name": "DistilBERT", "model_family": "transformer",
 "predicted_category": "Returns and Exchanges", "label_id": 2,
 "confidence": 0.92, "confidence_type": "softmax",
 "class_probabilities": {"Technical Support": 0.02, "...": "..."}, "inference_time_ms": 21.4}
```

`confidence` is `null` when a model gives no score (Linear SVM, the LLMs); the
app never invents one, so those predictions always go to human review.
Transformer confidence is the raw softmax maximum and is not calibrated;
Random Forest's is the share of trees voting for the class.

| Family | Models | Confidence |
|---|---|---|
| classical_ml | Linear SVM | none |
| classical_ml | Logistic Regression, Naive Bayes, Random Forest | `predict_proba` |
| transformer | DistilBERT, BERT | softmax |
| llm | Qwen2.5-3B zero-shot, few-shot | none |

## Human-in-the-Loop threshold

The threshold **0.70** was chosen on the **validation** split, never the test
split, from the deployed DistilBERT's 525 validation predictions
(`results/nlp/deberta_v3_small/diagnosis/validation_rows.csv`, macro F1 0.638794):

| Threshold | Sent to review | Auto-routed correct | Validation errors caught |
|---:|---:|---:|---:|
| 0.60 | 30% | 77.3% | 56% |
| **0.70** | **42%** | **82.0%** | **71%** |
| 0.80 | 55% | 87.6% | 85% |

Change it without editing code: `$env:HITL_CONFIDENCE_THRESHOLD = "0.8"` before starting the API.

The same threshold behaves differently per model (validation split, threshold 0.70):

| Model | Validation macro F1 | Sent to review | Auto-routed correct |
|---|---:|---:|---:|
| DistilBERT (default) | 0.639 | 42% | 82.0% |
| Logistic Regression | 0.685 | 37% | 82.3% |
| Naive Bayes | 0.653 | 27% | 75.3% |
| Random Forest | 0.693 | 86% | 98.6% |
| Linear SVM | 0.682 | 100% (no confidence) | – |

## Adding a model

1. Save the model so it predicts from the `text` column, e.g. a scikit-learn
   `Pipeline` with `joblib` (as Person 2 did in `models/ml/`).
2. Export the test results to `results/<workstream>/<model>/test_predictions.csv`
   with the same columns as `results/nlp/optimized/distilbert/test_predictions.csv`.
   Leave `confidence` and `prob_0..prob_4` empty if the model has no probabilities.
3. For a new model family, add an adapter class (short examples:
   `app/backend/classifiers/sklearn_model.py`, `llm.py`) and register it in `ADAPTERS`
   in `app/backend/classifiers/registry.py`. For an existing family only step 4 is needed.
4. Add an entry to `app/config/models.yaml`.

The Classify, Comparison, Dashboard and Review pages pick the new model up automatically.

Note for joining results across workstreams: on Windows, git checks the CSV
files out with CRLF line endings, so multi-line `text` values contain `\r\n`
there and `\n` on macOS. `text_sha256` therefore differs between Person 2
(Windows) and Person 3 (macOS) for the same email; join on `test_row_index`.

## CRISP-DM

| Phase | Where | This app |
|---|---|---|
| Business Understanding | Routing support email to the right department; humans check uncertain cases | Departments, queues and SLAs in `app/config/routing.yaml` |
| Data Understanding | `notebooks/data_preparation.ipynb`, `results/eda/` (Person 1) | Category names from `data/processed/label_mapping.json` |
| Data Preparation | `data/processed/` splits (Person 1) | Same text rule at inference time (`services/preprocessing.py`) |
| Modeling | Persons 2, 3, 4 | Models loaded unchanged through adapters |
| Evaluation | `results/ml/`, `results/nlp/`, `results/llm/` | Dashboard shows the exported test results; threshold chosen on validation data |
| **Deployment** | **This app** | API + UI, routing, human review, comparison, monitoring of latency |

## Demo scenario (about 5 minutes)

1. **Start**: `app\run_app.bat`. Sidebar shows "Backend online" and which models are ready.
2. **Confident case**: Classify Email → example *Duplicate charge* → Billing and Payments,
   ~98% → routed to Billing Department (24 h SLA).
3. **Urgent case**: example *Service down* → Incident Response Team, 1 h SLA.
4. **Uncertain case**: type a sales question, e.g. "We are interested in your product for
   our company and would like to know the pricing options." → below 0.70 → review ticket.
   This is the Sales ↔ Returns confusion found in Person 3's error analysis.
5. **Human in the loop**: open the Review Queue → correct the category to Sales and Pre-Sales
   → the email goes to the Sales Team.
6. **Comparison**: same email on Model Comparison → classical ML, Transformers (and LLMs
   if Ollama runs) side by side; disagreement or low confidence still asks for a human.
7. **Dashboard**: all models on the same 525 test emails. Key finding: the classical
   TF-IDF + Linear SVM (macro F1 0.691) beats fine-tuned DistilBERT (0.651) on this
   dataset, and the LLMs (0.46 / 0.38) trail; *Measure now* for latency on this laptop.
8. **API**: http://127.0.0.1:8000/docs, the same functions for other systems (e.g. a mail server).

## Folder structure

```
app/
├── backend/
│   ├── main.py              FastAPI app; loads config and models at startup
│   ├── settings.py          paths, threshold, limits
│   ├── schemas.py           request/response formats (Pydantic)
│   ├── api/routes.py        endpoints
│   ├── classifiers/         base.py (shared interface), registry.py, sklearn_model.py, transformer.py, llm.py
│   └── services/            preprocessing, routing, review (SQLite), evaluation, benchmark
├── frontend/
│   ├── streamlit_app.py     page menu
│   ├── api_client.py        all HTTP calls to the backend
│   ├── ui_common.py         sidebar status, demo emails
│   └── views/               classify, compare, dashboard, review_queue
├── config/                  models.yaml, routing.yaml
├── data/                    reviews.db at runtime (git-ignored)
├── tests/test_api.py
├── requirements.txt
└── run_app.bat
```

## Limitations

- Test-set results come from one balanced English split and one training seed per model.
- Softmax confidence is not calibrated; the threshold trades review workload against routing errors.
- LLM predictions have no confidence, so they always go to human review.
- The review queue is a local SQLite file for a single demo machine, without user accounts.
