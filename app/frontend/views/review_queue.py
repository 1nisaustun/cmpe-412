"""Page 4 – Human-in-the-Loop review queue.

Uncertain predictions from the Classify page wait here. A support agent
approves the model's category or corrects it; the final category decides the
department.
"""

import pandas as pd
import streamlit as st

import api_client
from api_client import ApiError
from ui_common import sidebar_backend_status

health, _ = sidebar_backend_status()
categories = health["categories"]

st.title("🧑‍💼 Human Review Queue")
st.caption(f"Emails land here when the model's confidence is below {health['confidence_threshold']:.2f} "
           "or the model gives no confidence score (LLMs). Approve the model's category or correct it.")

try:
    pending = api_client.list_reviews("pending")
    history = api_client.list_reviews()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

counts = pending["counts"]
resolved = counts["approved"] + counts["corrected"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Waiting", counts["pending"])
c2.metric("Approved", counts["approved"])
c3.metric("Corrected", counts["corrected"])
c4.metric("Model confirmed", f"{counts['approved'] / resolved:.0%}" if resolved else "–",
          help="Share of reviewed emails where the human kept the model's category.")

if st.button("↻ Refresh"):
    st.rerun()

if "review_message" in st.session_state:
    st.success(st.session_state.pop("review_message"))

# Only the chosen view is drawn. (Tables drawn inside a hidden st.tabs tab can
# render without their columns, so tabs are not used here.)
waiting_label, reviewed_label = f"Waiting ({counts['pending']})", f"Reviewed ({resolved})"
view = st.segmented_control("Show", [waiting_label, reviewed_label], default=waiting_label,
                            label_visibility="collapsed") or waiting_label

# --- Waiting tickets ----------------------------------------------------------
if view == waiting_label:
    if not pending["reviews"]:
        st.info("No emails are waiting for review. Uncertain predictions from **Classify Email** appear here.")

    for ticket in pending["reviews"]:
        with st.container(border=True):
            confidence = ("no score" if ticket["confidence"] is None
                          else f"{ticket['confidence']:.1%}")
            st.markdown(f"**#{ticket['id']} · {ticket['subject'] or '(no subject)'}**")
            st.text(ticket["body"])  # plain text: customer content is never rendered as markdown
            st.caption(f"{ticket['model_name']} predicted **{ticket['predicted_category']}** "
                       f"({confidence}) → suggested **{ticket['suggested_department']}** · "
                       f"{ticket['reason']} · received {ticket['created_at'].replace('T', ' ')} UTC")

            with st.form(f"review_{ticket['id']}"):
                action = st.radio("Decision", ["Approve model's category", "Correct the category"],
                                  horizontal=True, key=f"action_{ticket['id']}")
                others = [c for c in categories if c != ticket["predicted_category"]]
                # No pre-selected value, so a correction is never sent to a category by accident.
                new_category = st.selectbox("Correct category (only used when correcting)", others, index=None,
                                            placeholder="Choose the right category",
                                            key=f"category_{ticket['id']}")
                note = st.text_input("Note (optional)", max_chars=1000, key=f"note_{ticket['id']}")
                if st.form_submit_button("Submit decision", type="primary"):
                    approve = action.startswith("Approve")
                    if not approve and new_category is None:
                        st.warning("Choose the right category before submitting a correction.")
                        st.stop()
                    try:
                        result = api_client.decide_review(
                            ticket["id"], "approve" if approve else "correct",
                            None if approve else new_category, note or None)
                    except ApiError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.review_message = (
                            f"Ticket #{result['id']} {result['status']}: routed to "
                            f"{result['final_department']} ({result['final_category']}).")
                        st.rerun()

# --- Reviewed tickets ---------------------------------------------------------
else:
    done = [t for t in history["reviews"] if t["status"] != "pending"]
    if not done:
        st.info("No reviewed emails yet.")
    else:
        st.dataframe(pd.DataFrame([{
            "#": t["id"],
            "Subject": t["subject"],
            "Model": t["model_name"],
            "Model category": t["predicted_category"],
            "Confidence": t["confidence"],
            "Decision": t["status"],
            "Final category": t["final_category"],
            "Department": t["final_department"],
            "Note": t["reviewer_note"],
            "Reviewed (UTC)": (t["reviewed_at"] or "").replace("T", " "),
        } for t in done]), hide_index=True, width="stretch", column_config={
            "Confidence": st.column_config.NumberColumn(format="%.3f")})
