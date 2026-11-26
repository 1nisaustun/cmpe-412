"""Streamlit UI – email classification and routing screen.

Run from the repository root (with the backend already running):
    .\\.venv\\Scripts\\python.exe -m streamlit run app/frontend/streamlit_app.py
"""

import pandas as pd
import streamlit as st

import api_client
from api_client import ApiError

st.set_page_config(page_title="Email Router", page_icon="📧", layout="wide")

# Example emails written for the demo (not taken from the test set).
EXAMPLES = {
    "— choose an example —": ("", ""),
    "Duplicate charge": (
        "Charged twice for my subscription",
        "Hello, I noticed two identical charges on my credit card for this month's subscription. "
        "Could you please refund the duplicate payment?",
    ),
    "Wrong product": ("Wrong item", "I received the wrong product and would like to request a refund."),
    "Service down": (
        "Service unavailable",
        "Our dashboard has been unreachable for two hours and none of our users can log in.",
    ),
    "Pricing question": (
        "Enterprise plan pricing",
        "We are a team of 50 people considering your enterprise plan. "
        "Could you send pricing details and arrange a product demo?",
    ),
    "Crash after update": (
        "Error after software update",
        "After installing the latest update, the application crashes every time I try to export a report. "
        "I have already reinstalled it.",
    ),
    "Vague request": ("Question about my order", "Hi, I have a question about my recent order. Can someone contact me?"),
}


@st.cache_data(ttl=10, show_spinner=False)
def load_backend_state():
    """Health and model list, cached for 10 s so every click does not re-query."""
    return api_client.get_health(), api_client.get_models()


def fill_example():
    subject, body = EXAMPLES[st.session_state.example]
    st.session_state.subject = subject
    st.session_state.body = body
    st.session_state.pop("result", None)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ System")
    try:
        health, models = load_backend_state()
    except ApiError as exc:
        st.error(str(exc))
        st.markdown("Start the backend in another terminal:")
        st.code(".\\.venv\\Scripts\\python.exe -m uvicorn app.backend.main:app --port 8000", language="powershell")
        if st.button("Retry"):
            st.cache_data.clear()
            st.rerun()
        st.stop()

    ready = [m for m in models["models"] if m["status"] == "ready"]
    not_ready = [m for m in models["models"] if m["status"] != "ready"]
    st.success(f"Backend online · {health['models_ready']}/{health['models_configured']} models ready")

    if not ready:
        st.error("No model is available. Check the backend log.")
        st.stop()

    keys = [m["key"] for m in ready]
    names = {m["key"]: f"{m['display_name']} ({m['family']})" for m in ready}
    default_index = keys.index(models["default_model"]) if models["default_model"] in keys else 0
    model_key = st.selectbox("Model", keys, index=default_index, format_func=names.get)

    st.metric("Human review threshold", f"{health['confidence_threshold']:.2f}")
    st.caption("Predictions below this confidence are sent to a human reviewer.")

    if not_ready:
        with st.expander(f"Unavailable models ({len(not_ready)})"):
            for m in not_ready:
                st.markdown(f"**{m['display_name']}** – {m['status']}")
                if m["error"]:
                    st.caption(m["error"])

# --------------------------------------------------------------- main page
st.title("📧 Intelligent Customer Support Email Router")
st.caption("Classifies an incoming support email, routes it to a department, "
           "and flags uncertain predictions for human review.")

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Incoming email")
    st.selectbox("Load an example", list(EXAMPLES), key="example", on_change=fill_example)
    with st.form("email_form"):
        subject = st.text_input("Subject", key="subject", max_chars=500)
        body = st.text_area("Body", key="body", height=220, max_chars=10_000)
        submitted = st.form_submit_button("Classify", type="primary", width="stretch")

    if submitted:
        if not subject.strip() and not body.strip():
            st.warning("Please enter a subject or a body.")
        else:
            try:
                with st.spinner("Classifying..."):
                    st.session_state.result = api_client.classify(subject, body, model_key)
            except ApiError as exc:
                st.session_state.pop("result", None)
                st.error(str(exc))

with right:
    st.subheader("2. Result")
    result = st.session_state.get("result")
    if result is None:
        st.info("Enter an email and press **Classify**.")
    else:
        prediction, routing = result["prediction"], result["routing"]
        confidence = prediction["confidence"]

        # Routing decision first: this is what the support team acts on.
        if routing["needs_human_review"]:
            st.warning(f"🧑‍💼 **Sent to {routing['assigned_queue']} queue for human review**  \n"
                       f"{routing['reason']}  \nSuggested department: **{routing['suggested_department']}**")
        else:
            st.success(f"✅ **Routed to {routing['suggested_department']}** "
                       f"(queue `{routing['assigned_queue']}`, target response {routing['sla_hours']:g} h)  \n"
                       f"{routing['reason']}")

        # Category names are long, so they get their own line instead of a metric tile.
        st.caption("Predicted category")
        st.markdown(f"### {prediction['predicted_category']}")
        st.caption(f"Model: **{prediction['model_name']}** ({prediction['model_family']})")
        c1, c2 = st.columns(2)
        c1.metric("Confidence", "not provided" if confidence is None else f"{confidence:.1%}")
        c2.metric("Inference time", f"{prediction['inference_time_ms']:.0f} ms")

        if prediction["class_probabilities"]:
            st.markdown("**Score per category**")
            scores = (pd.DataFrame(prediction["class_probabilities"].items(), columns=["Category", "Score"])
                      .sort_values("Score", ascending=False))
            st.dataframe(
                scores, hide_index=True, width="stretch",
                column_config={"Score": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0)},
            )
        if prediction["confidence_type"] == "softmax":
            st.caption("Confidence is the model's softmax score. It is not calibrated, "
                       "so 90% does not mean the prediction is correct 9 times out of 10.")

        with st.expander("API response (JSON)"):
            st.json(result)

st.divider()
st.caption("CMPE412 Group 9 · CRISP-DM Deployment phase · Models: data/processed splits (Person 1), "
           "Transformer models (Person 3)")
