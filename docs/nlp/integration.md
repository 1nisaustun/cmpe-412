# Email router integration

Use the optimized model archive `CMPE412_Group9_Transformer_Models.zip`. DistilBERT is the default because its validation Macro F1 was 0.638794. The archive also provides the validation-selected BERT at 0.606574. Both are self-contained local Hugging Face exports. [Frozen selection](../../results/nlp/optimized_selection.json) · [Archive integrity and extracted-model checks](../../results/nlp/bundle_verification.json)

## Install and load once

Extract the complete `cmpe412_transformers/` directory from the ZIP under `artifacts/nlp/`. It contains `selection.json`, `label_mapping.json`, a standalone copy of `inference.py`, minimal pinned dependencies, a README and two model directories. Each model directory contains safetensors weights, model configuration, all tokenizer files and a training manifest with checksums. Use Python 3.12. The archive's `requirements.txt` lists the three runtime packages.

Initialize one router at application startup. The request handler only calls the instance method. The code runs from the repository root.

```python
from pathlib import Path
from src.nlp.inference import load_email_classifier

bundle = Path("artifacts/nlp/cmpe412_transformers")
router = load_email_classifier(bundle)

def classify_email(subject: str | None, body: str | None) -> dict:
    return router.predict_email(subject, body)

result = classify_email("Invoice query", "My subscription was charged twice this month.")
```

The selected model returned **Billing and Payments** (ID 1) for this example with confidence approximately 0.9774. The loader reads local files, checks the stored class IDs against the packaged mapping and uses MPS when available or CPU otherwise. Pass `model_name="bert"` to load BERT or `device="cpu"` to select CPU explicitly. To use the ZIP by itself, run from its extracted top-level directory, import `load_email_classifier` from `inference` and pass `Path(".")`.

## Request and response

The two-field method strips available input and joins subject and body with a newline, matching training. Either field may be empty or `None`. A wholly blank email raises `ValueError`. For a prepared `text` field call `router.predict(text)`. Both paths apply the model's saved 256-token cap.

| Field | Type and interpretation |
|---|---|
| `label_id` | Integer project class ID, 0 through 4 |
| `label` | Queue name from the saved configuration |
| `confidence` | Maximum raw softmax score. It is uncalibrated. Estimating the probability of a correct route would require an independent calibration assessment. |
| `class_probabilities` | All five queue names mapped to softmax scores in numeric label order |

The final checks reloaded each optimized model/tokenizer pair on MPS, compared all probabilities on three emails and exercised the single-email API. Both extracted ZIP models also passed independent offline CPU prediction and checksum verification. [MPS reload results](../../results/nlp/optimized/evaluation.json) · [ZIP verification](../../results/nlp/bundle_verification.json)

## Align predictions with other workstreams

Each optimized `test_predictions.csv` has 525 rows in original test CSV record order. The first data record has `test_row_index=0`; a quoted multiline email still counts as one record. `text_sha256` hashes the exact UTF-8 combined text. Additional columns hold the true and predicted IDs and names, confidence and `prob_0` through `prob_4`. Check the test CSV checksum, align on row index and text hash, then recompute each method's metrics on the same rows when comparing an LLM subset. [DistilBERT predictions](../../results/nlp/optimized/distilbert/test_predictions.csv) · [BERT predictions](../../results/nlp/optimized/bert/test_predictions.csv)
