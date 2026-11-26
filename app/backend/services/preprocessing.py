"""Turn an incoming email into the model input text.

This is exactly the rule used to build the `text` column in
notebooks/data_preparation.ipynb (Person 1), and the same rule as
EmailClassifier.predict_email() in src/nlp/inference.py (Person 3):

    text = (subject.strip() + "\n" + body.strip()).strip()

No lower-casing, stop-word removal or other cleaning is applied, because the
models were trained on text prepared this way. Every adapter receives the same
text, so all models are compared on identical input.
"""


def build_email_text(subject: str | None, body: str | None) -> str:
    return f"{(subject or '').strip()}\n{(body or '').strip()}".strip()
