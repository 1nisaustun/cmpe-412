"""Prompting, Ollama calls and answer parsing for the LLM email router.

Only the standard library is used, so the module runs in any Python 3.9+ environment
with a local Ollama server (default http://localhost:11434).
"""

import csv
import json
import os
import random
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "llm"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
SEED = 42
SHOTS_PER_CLASS = 2
NUM_CTX = 4096

LABELS = {
    0: "Technical Support",
    1: "Billing and Payments",
    2: "Returns and Exchanges",
    3: "Service Outages and Maintenance",
    4: "Sales and Pre-Sales",
}
NAME_TO_ID = {name: i for i, name in LABELS.items()}

DESCRIPTIONS = {
    "Technical Support": "problems using a product or software: bugs, errors, setup, configuration, integration, data or security issues",
    "Billing and Payments": "invoices, charges, refunds of payments, subscriptions, payment methods, pricing disputes",
    "Returns and Exchanges": "returning, exchanging or replacing a purchased product, damaged or wrong items, return status",
    "Service Outages and Maintenance": "a service, platform or system being down, unavailable or degraded, outages, scheduled maintenance",
    "Sales and Pre-Sales": "questions before buying: product information, features, quotes, licensing, demos, partnerships",
}

SYSTEM_PROMPT = (
    "You are an email router for a company's customer support desk. "
    "Read the customer email and assign it to exactly one department.\n\n"
    "Departments:\n"
    + "\n".join(f"- {name}: {desc}" for name, desc in DESCRIPTIONS.items())
    + '\n\nAnswer only with JSON of the form {"category": "<department name>"} '
    "using one of the department names exactly as written."
)

# Structured output: Ollama constrains decoding to this JSON schema.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": list(LABELS.values())}},
    "required": ["category"],
}


def read_split(split):
    """Same reader as src/nlp/common.py, so `text` and its hash match exactly."""
    with (DATA / f"{split}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label_id"] = int(row["label_id"])
    return rows


def select_few_shot(train_rows, per_class=SHOTS_PER_CLASS, seed=SEED):
    """Pick `per_class` training emails per label with a fixed seed, interleaved by class."""
    rng = random.Random(seed)
    picked = {i: rng.sample([r for r in train_rows if r["label_id"] == i], per_class) for i in LABELS}
    return [picked[i][k] for k in range(per_class) for i in LABELS]


def user_message(text):
    return f"Email:\n{text.strip()}"


def build_messages(text, mode, examples=None):
    """Chat messages. Few-shot examples are fixed user/assistant turns placed before the query,
    so the shared prefix is identical for every email and Ollama can reuse its KV cache."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "few_shot":
        for ex in examples:
            messages.append({"role": "user", "content": user_message(ex["text"])})
            messages.append({"role": "assistant", "content": json.dumps({"category": LABELS[ex["label_id"]]})})
    elif mode != "zero_shot":
        raise ValueError(f"mode must be 'zero_shot' or 'few_shot', got {mode!r}")
    messages.append({"role": "user", "content": user_message(text)})
    return messages


def call_ollama(messages, model=DEFAULT_MODEL, timeout=600):
    body = {
        "model": model,
        "messages": messages,
        "format": ANSWER_SCHEMA,
        "stream": False,
        "keep_alive": "60m",
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX},
    }
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def parse_answer(content):
    """Return the label id for a model answer, or None if it is not a valid category."""
    try:
        category = json.loads(content).get("category", "")
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(category, str):
        return None
    for name, i in NAME_TO_ID.items():
        if category.strip().lower() == name.lower():
            return i
    return None


def classify(text, mode, examples=None, model=DEFAULT_MODEL):
    """Classify one email. Retries once on an invalid answer.

    Returns a dict with label_id (None on parse error), raw answers, attempts, timing and token counts.
    """
    messages = build_messages(text, mode, examples)
    record = {"raw": [], "attempts": 0, "prompt_eval_count": 0, "eval_count": 0, "seconds": 0.0}
    label_id = None
    for _ in range(2):
        start = time.perf_counter()
        resp = call_ollama(messages, model)
        record["seconds"] += time.perf_counter() - start
        record["attempts"] += 1
        record["prompt_eval_count"] += resp.get("prompt_eval_count", 0)
        record["eval_count"] += resp.get("eval_count", 0)
        content = resp["message"]["content"]
        record["raw"].append(content)
        label_id = parse_answer(content)
        if label_id is not None:
            break
    record["label_id"] = label_id
    return record


_FEW_SHOT_CACHE = None


def predict(text, mode="zero_shot", model=DEFAULT_MODEL):
    """Integration entry point.

    >>> predict("My card was charged twice this month.", mode="few_shot")
    (1, 'Billing and Payments')

    Returns (label_id, label_name). On an unparseable answer after one retry returns (None, "parse_error").
    """
    global _FEW_SHOT_CACHE
    if not text or not text.strip():
        raise ValueError("text is empty")
    examples = None
    if mode == "few_shot":
        if _FEW_SHOT_CACHE is None:
            _FEW_SHOT_CACHE = select_few_shot(read_split("train"))
        examples = _FEW_SHOT_CACHE
    label_id = classify(text, mode, examples, model)["label_id"]
    if label_id is None:
        return None, "parse_error"
    return label_id, LABELS[label_id]
