"""Code shared by the Streamlit pages: backend status in the sidebar and demo emails."""

import streamlit as st

import api_client
from api_client import ApiError

# Example emails written for the demo (not taken from the dataset).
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
def _backend_state():
    """Health and model list, cached for 10 s so every click does not re-query."""
    return api_client.get_health(), api_client.get_models()


def sidebar_backend_status() -> tuple[dict, dict]:
    """Show backend status in the sidebar and return (health, models).

    Stops the page with instructions if the backend cannot be reached.
    """
    with st.sidebar:
        try:
            health, models = _backend_state()
        except ApiError as exc:
            st.error(str(exc))
            st.markdown("Start the backend in another terminal:")
            st.code(".\\.venv\\Scripts\\python.exe -m uvicorn app.backend.main:app --port 8000",
                    language="powershell")
            if st.button("Retry"):
                st.cache_data.clear()
                st.rerun()
            st.stop()

        st.success(f"Backend online · {health['models_ready']}/{health['models_configured']} models ready")
        not_ready = [m for m in models["models"] if m["status"] != "ready"]
        if not_ready:
            with st.expander(f"Unavailable models ({len(not_ready)})"):
                for m in not_ready:
                    st.markdown(f"**{m['display_name']}** – {m['status']}")
                    if m["error"]:
                        st.caption(m["error"])
    return health, models


def ready_models(models: dict) -> list[dict]:
    return [m for m in models["models"] if m["status"] == "ready"]


def model_label(model: dict) -> str:
    return f"{model['display_name']} ({model['family']})"


def example_picker(prefix: str) -> None:
    """Selectbox that fills the `<prefix>subject` / `<prefix>body` inputs with a demo email."""

    def fill():
        subject, body = EXAMPLES[st.session_state[f"{prefix}example"]]
        st.session_state[f"{prefix}subject"] = subject
        st.session_state[f"{prefix}body"] = body
        st.session_state.pop(f"{prefix}result", None)

    st.selectbox("Load an example", list(EXAMPLES), key=f"{prefix}example", on_change=fill)
