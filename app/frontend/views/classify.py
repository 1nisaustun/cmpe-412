"""Page 1 – classify one email with one model and show where it is routed."""

import pandas as pd
import streamlit as st

import api_client
from api_client import ApiError
from ui_common import example_picker, model_label, ready_models, sidebar_backend_status

health, models = sidebar_backend_status()
ready = ready_models(models)
if not ready:
    st.error("No model is available. Check the backend log.")
    st.stop()

with st.sidebar:
    keys = [m["key"] for m in ready]
    labels = {m["key"]: model_label(m) for m in ready}
    default_index = keys.index(models["default_model"]) if models["default_model"] in keys else 0
    model_key = st.selectbox("Model", keys, index=default_index, format_func=labels.get)
    st.metric("Human review threshold", f"{health['confidence_threshold']:.2f}")
    st.caption("Predictions below this confidence are sent to a human reviewer.")

st.title("📧 Intelligent Customer Support Email Router")
st.caption("Classifies an incoming support email, routes it to a department, "
           "and flags uncertain predictions for human review.")

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Incoming email")
    example_picker(prefix="")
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
            st.warning(f"🧑‍💼 **Sent to {routing['assigned_queue']} queue for human review**"
                       f" (ticket #{result['review_id']})  \n"
                       f"{routing['reason']}  \nSuggested department: **{routing['suggested_department']}**")
            st.page_link("views/review_queue.py", label="Open the Review Queue", icon="➡️")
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
