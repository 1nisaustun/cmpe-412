"""Streamlit UI entry point: sets up the page menu.

Run from the repository root (with the backend already running):
    .\\.venv\\Scripts\\python.exe -m streamlit run app/frontend/streamlit_app.py

Each page lives in app/frontend/views/. Shared code is in ui_common.py and all
backend calls go through api_client.py.
"""

import streamlit as st

st.set_page_config(page_title="Email Router", page_icon="📧", layout="wide")

page = st.navigation([
    st.Page("views/classify.py", title="Classify Email", icon="📧", default=True),
    st.Page("views/compare.py", title="Model Comparison", icon="⚖️"),
    st.Page("views/dashboard.py", title="Dashboard", icon="📊"),
    st.Page("views/review_queue.py", title="Review Queue", icon="🧑‍💼"),
])
page.run()

st.divider()
st.caption("CMPE412 Group 9 · CRISP-DM Deployment phase · Data preparation (Person 1) · "
           "Transformer models (Person 3) · Integration (Person 5)")
