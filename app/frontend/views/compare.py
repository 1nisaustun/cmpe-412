"""Page 2 – classify the same email with several models and compare their answers."""

import altair as alt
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

st.title("⚖️ Model Comparison")
st.caption("The same email is classified by every selected model. "
           "Disagreement between models is a useful signal that the email is ambiguous.")

labels = {m["key"]: model_label(m) for m in ready}
selected = st.multiselect("Models to compare", list(labels), default=list(labels), format_func=labels.get)

example_picker(prefix="cmp_")
with st.form("compare_form"):
    subject = st.text_input("Subject", key="cmp_subject", max_chars=500)
    body = st.text_area("Body", key="cmp_body", height=140, max_chars=10_000)
    submitted = st.form_submit_button("Compare models", type="primary")

if submitted:
    if not selected:
        st.warning("Select at least one model.")
    elif not subject.strip() and not body.strip():
        st.warning("Please enter a subject or a body.")
    else:
        try:
            with st.spinner("Running models..."):
                st.session_state.cmp_result = api_client.compare(subject, body, selected)
        except ApiError as exc:
            st.session_state.pop("cmp_result", None)
            st.error(str(exc))

result = st.session_state.get("cmp_result")
if result is None:
    st.info("Enter an email and press **Compare models**.")
    st.stop()

succeeded = [r for r in result["results"] if r["ok"]]
failed = [r for r in result["results"] if not r["ok"]]

# --- Agreement summary --------------------------------------------------------
uncertain = [r["model_name"] for r in succeeded if r["routing"]["needs_human_review"]]
if succeeded and result["all_agree"] and uncertain:
    # Agreement on a low-confidence answer is not a reason to trust it.
    category = next(iter(result["votes"]))
    st.warning(f"⚠️ All {len(succeeded)} models predict **{category}**, but "
               f"{', '.join(uncertain)} {'is' if len(uncertain) == 1 else 'are'} below the confidence threshold. "
               "A human should check this email.")
elif succeeded and result["all_agree"]:
    category = next(iter(result["votes"]))
    st.success(f"✅ All {len(succeeded)} models agree with sufficient confidence: **{category}**")
elif succeeded:
    lines = [f"**{category}**: {', '.join(names)}" for category, names in result["votes"].items()]
    st.warning("⚠️ The models disagree. A human should check this email.  \n" + "  \n".join(lines))
for r in failed:
    st.error(f"{r['model_name']}: {r['error']}")

# --- Side-by-side table ---------------------------------------------------------
if succeeded:
    rows = []
    for r in succeeded:
        p, routing = r["prediction"], r["routing"]
        rows.append({
            "Model": p["model_name"],
            "Family": p["model_family"],
            "Predicted category": p["predicted_category"],
            "Confidence": p["confidence"],  # None stays empty: no invented value
            "Inference (ms)": round(p["inference_time_ms"], 1),
            "Routing": "🧑‍💼 Human review" if routing["needs_human_review"] else routing["suggested_department"],
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={"Confidence": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0)},
    )
    st.caption(f"Human review threshold: {health['confidence_threshold']:.2f}. "
               "An empty confidence means the model does not provide a score.")

    # --- Scores per category, grouped by model ---------------------------------
    score_rows = [
        {"Model": r["prediction"]["model_name"], "Category": category, "Score": score}
        for r in succeeded if r["prediction"]["class_probabilities"]
        for category, score in r["prediction"]["class_probabilities"].items()
    ]
    if score_rows:
        st.markdown("**Score per category**")
        chart = (
            alt.Chart(pd.DataFrame(score_rows))
            .mark_bar()
            .encode(
                y=alt.Y("Category:N", title=None, axis=alt.Axis(labelLimit=260)),
                yOffset="Model:N",
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Model", "Category", alt.Tooltip("Score:Q", format=".3f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

with st.expander("API response (JSON)"):
    st.json(result)
