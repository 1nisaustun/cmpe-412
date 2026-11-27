"""Page 3 – model performance dashboard (CRISP-DM Evaluation results)."""

import altair as alt
import pandas as pd
import streamlit as st

import api_client
from api_client import ApiError
from ui_common import model_label, ready_models, sidebar_backend_status

_, models = sidebar_backend_status()

st.title("📊 Model Performance Dashboard")
st.caption("Results of the CRISP-DM Evaluation phase on the held-out test split (525 emails). "
           "The models are not run again here: the values come from each workstream's exported predictions.")

try:
    metrics = api_client.get_metrics()["models"]
except ApiError as exc:
    st.error(str(exc))
    st.stop()

available = [m for m in metrics if m["available"]]
missing = [m for m in metrics if not m["available"]]
if not available:
    st.warning("No evaluation results are available yet.")
    st.stop()

# --- Summary table ------------------------------------------------------------
st.subheader("Overall performance")
summary = pd.DataFrame([{
    "Model": m["display_name"],
    "Family": m["family"],
    "Accuracy": m["accuracy"],
    "Macro precision": m["macro_precision"],
    "Macro recall": m["macro_recall"],
    "Macro F1": m["macro_f1"],
    "Test emails": m["test_rows"],
    "No answer": m["no_prediction"],
} for m in available]).sort_values("Macro F1", ascending=False)

score_format = st.column_config.NumberColumn(format="%.3f")
st.dataframe(summary, hide_index=True, width="stretch", column_config={
    c: score_format for c in ("Accuracy", "Macro precision", "Macro recall", "Macro F1")})
st.caption("Computed from each model's exported test predictions (`test_predictions.csv`); "
           "the app's tests check they equal the numbers each workstream published. "
           "Macro scores give each of the five categories equal weight. "
           "\"No answer\" counts emails the model returned no valid category for (counted as wrong).")

long = summary.melt(id_vars="Model", value_vars=["Accuracy", "Macro precision", "Macro recall", "Macro F1"],
                    var_name="Metric", value_name="Score")
st.altair_chart(
    alt.Chart(long).mark_bar().encode(
        x=alt.X("Metric:N", title=None, sort=["Accuracy", "Macro precision", "Macro recall", "Macro F1"],
                axis=alt.Axis(labelAngle=0)),
        xOffset="Model:N",
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
        tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")],
    ).properties(height=300),
    width="stretch",
)

# --- Per-model details ----------------------------------------------------------
st.subheader("Confusion matrix and per-category results")
st.caption("Rows are the true category, columns the predicted one. The diagonal shows correct routings.")

# Only the chosen model is drawn. (Charts and tables drawn inside a hidden
# st.tabs tab render squeezed, so tabs are not used here.)
names = [m["display_name"] for m in available]
chosen = st.segmented_control("Model", names, default=names[0], label_visibility="collapsed") or names[0]
for m in available:
    if m["display_name"] == chosen:
        labels = m["confusion_labels"]
        cells = pd.DataFrame([
            {"True category": true, "Predicted category": pred, "Emails": m["confusion_matrix"][i][j]}
            for i, true in enumerate(labels) for j, pred in enumerate(labels)
        ])
        high = max(map(max, m["confusion_matrix"])) / 2
        base = alt.Chart(cells).encode(
            # Long names: one word per line, and never hide a label to avoid overlap.
            x=alt.X("Predicted category:N", sort=labels, axis=alt.Axis(
                labelAngle=0, labelOverlap=False, labelExpr="split(datum.label, ' ')")),
            y=alt.Y("True category:N", sort=labels, axis=alt.Axis(labelLimit=220)),
        )
        heatmap = base.mark_rect().encode(
            color=alt.Color("Emails:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["True category", "Predicted category", "Emails"],
        )
        numbers = base.mark_text(fontSize=14).encode(
            text="Emails:Q",
            color=alt.condition(alt.datum.Emails > high, alt.value("white"), alt.value("black")),
        )
        # Stacked, not side by side: the matrix needs the full width on small screens and projectors.
        st.altair_chart((heatmap + numbers).properties(height=380), width="stretch")
        per_class = pd.DataFrame(m["per_class"])[["label", "precision", "recall", "f1", "support"]]
        per_class.columns = ["Category", "Precision", "Recall", "F1", "Emails"]
        st.dataframe(per_class, hide_index=True, width="stretch", column_config={
            c: score_format for c in ("Precision", "Recall", "F1")})

# --- Latency --------------------------------------------------------------------
st.subheader("Inference time")
reported = pd.DataFrame([{
    "Model": m["display_name"],
    "Median (ms)": m["latency"]["median_ms"],
    "95th percentile (ms)": m["latency"]["p95_ms"],
    "Emails timed": m["latency"]["samples"],
    "Measured on": m["latency_note"] or "not stated",
} for m in available if m["latency"]])
if not reported.empty:
    st.markdown("**Reported by the model authors**")
    st.dataframe(reported, hide_index=True, width="stretch", column_config={
        "Median (ms)": st.column_config.NumberColumn(format="%.1f"),
        "95th percentile (ms)": st.column_config.NumberColumn(format="%.1f")})

st.markdown("**Measured on this machine**")
st.caption("Person 3's protocol: 8 validation emails as warm-up, then the next N classified one at a time. "
           "Transformers take a few seconds; LLMs need about 3 s per email, so they are not selected by default.")
ready = ready_models(models)
labels = {m["key"]: model_label(m) for m in ready}
bench_keys = st.multiselect("Models to time", list(labels), format_func=labels.get,
                            default=[m["key"] for m in ready if m["family"] != "llm"])
samples = st.number_input("Emails to time (after warm-up)", min_value=8, max_value=200, value=64, step=8)
if st.button("Measure now", disabled=not bench_keys):
    try:
        with st.spinner("Timing models on validation emails..."):
            st.session_state.benchmark = api_client.run_benchmark(bench_keys, int(samples))
    except ApiError as exc:
        st.error(str(exc))

bench = st.session_state.get("benchmark")
if bench:
    rows = [{
        "Model": r["model_name"],
        "Median (ms)": r["latency"]["median_ms"] if r["ok"] else None,
        "95th percentile (ms)": r["latency"]["p95_ms"] if r["ok"] else None,
        "Emails timed": r["latency"]["samples"] if r["ok"] else None,
        "Note": "" if r["ok"] else r["error"],
    } for r in bench["results"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Median (ms)": st.column_config.NumberColumn(format="%.1f"),
        "95th percentile (ms)": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"Hardware: {bench['hardware']}")

# --- Models without results -----------------------------------------------------
if missing:
    with st.expander(f"Models without evaluation results ({len(missing)})"):
        for m in missing:
            st.markdown(f"**{m['display_name']}**: {m['error']}")
