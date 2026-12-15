"""Streamlit UI for ReMatter AI.

Connects the green-themed web interface to `agent.py`, `rag.py`, and
`tools.py` without duplicating any retrieval, tool, or agent reasoning logic.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
import streamlit as st

from agent import ReMatterAgent
from rag import MaterialRAG
from tools import (
    AVAILABLE_TOOLS,
    DEFAULT_GROQ_MODEL,
    TOOL_CALLING_MODELS,
    check_model_tool_calling_support,
    get_groq_api_key,
    redact_api_key,
)

load_dotenv()

KB_PATH = Path(__file__).parent / "knowledge_base.txt"

EXAMPLE_OBJECTS: List[Dict[str, str]] = [
    {
        "label": "Wooden chair (loose leg)",
        "object": "Wooden dining chair",
        "condition": "One leg is loose and wobbly, want to fix it",
    },
    {
        "label": "Swollen phone battery",
        "object": "Smartphone lithium-ion battery",
        "condition": "Swollen and getting warm",
    },
    {
        "label": "Empty PET water bottle",
        "object": "Plastic PET water bottle",
        "condition": "Empty, clean, and intact",
    },
    {
        "label": "Broken glass jar",
        "object": "Glass jam jar",
        "condition": "Shattered into sharp broken shards on floor",
    },
    {
        "label": "Greasy pizza box",
        "object": "Cardboard pizza box",
        "condition": "Bottom half soaked with cheese and grease",
    },
    {
        "label": "Worn cotton t-shirt",
        "object": "Cotton t-shirt",
        "condition": "Torn sleeve, clean fabric, want to upcycle",
    },
]


def inject_green_theme_css() -> None:
    """Apply a responsive green-themed stylesheet for desktop and mobile."""
    st.markdown(
        """
        <style>
        /* Page background and high-contrast widget typography */
        .stApp {
            background-color: #f4faf5;
            color: #16301a;
        }
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        .stRadio label,
        .stRadio div[role="radiogroup"] p {
            color: #16301a !important;
            font-weight: 600;
        }
        .stTextInput input {
            background-color: #ffffff !important;
            color: #16301a !important;
            border: 1px solid #81c784 !important;
            border-radius: 8px !important;
        }
        .stSelectbox div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #16301a !important;
            border: 1px solid #81c784 !important;
            border-radius: 8px !important;
        }
        /* Header banner */
        .rematter-header {
            background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #43a047 100%);
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(27, 94, 32, 0.16);
        }
        .rematter-header h1 {
            margin: 0;
            font-size: clamp(1.6rem, 3vw, 2.2rem);
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #ffffff;
        }
        .rematter-header p {
            margin: 0.35rem 0 0 0;
            font-size: clamp(0.95rem, 1.8vw, 1.08rem);
            color: #e8f5e9;
        }
        /* Result summary cards */
        .rematter-card {
            background: #ffffff;
            border: 1px solid #c8e6c9;
            border-left: 5px solid #2e7d32;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .rematter-card-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #2e7d32;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .rematter-card-value {
            font-size: 1.02rem;
            font-weight: 600;
            color: #16301a;
            word-break: break-word;
        }
        .risk-badge {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .risk-low { background: #e8f5e9; color: #1b5e20; }
        .risk-medium { background: #fff8e1; color: #e65100; }
        .risk-high, .risk-critical { background: #ffebee; color: #b71c1c; }

        /* Primary buttons in eco-green */
        div.stButton > button[kind="primary"] {
            background-color: #2e7d32;
            border-color: #2e7d32;
            color: #ffffff;
            font-weight: 600;
            border-radius: 8px;
            width: 100%;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1b5e20;
            border-color: #1b5e20;
        }
        /* Responsive adjustments for mobile screens */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-top: 1rem !important;
            }
            .rematter-header {
                padding: 1rem 1.1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_rag_engine() -> MaterialRAG:
    """Load and cache the TF-IDF RAG engine once across reruns."""
    return MaterialRAG(kb_path=KB_PATH)


def get_agent(api_key: str, model_name: str) -> ReMatterAgent:
    """Instantiate ReMatterAgent connected to the cached RAG engine."""
    return ReMatterAgent(
        api_key=api_key or None,
        model=model_name or None,
        rag=get_rag_engine(),
    )


def init_session_state() -> None:
    """Initialize Streamlit session state keys safely without exposing secrets."""
    default_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    defaults = {
        "chat_history": [],
        "last_result": None,
        "object_input": "",
        "condition_input": "",
        "operating_mode": "Automatic Agent Mode",
        "manual_tool": AVAILABLE_TOOLS[0],
        # Never pre-populate widget state with GROQ_API_KEY from .env
        "groq_api_key": "",
        "groq_model": default_model if default_model in TOOL_CALLING_MODELS else DEFAULT_GROQ_MODEL,
        "custom_groq_model": "" if default_model in TOOL_CALLING_MODELS else default_model,
        "groq_check_status": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_conversation() -> None:
    """Reset chat history, analysis results, and input fields."""
    st.session_state.chat_history = []
    st.session_state.last_result = None
    st.session_state.object_input = ""
    st.session_state.condition_input = ""


def load_example(obj: str, cond: str) -> None:
    """Populate the object and condition fields from a sidebar example."""
    st.session_state.object_input = obj
    st.session_state.condition_input = cond


def build_query_text(object_text: str, condition_text: str) -> str:
    """Combine object and optional condition inputs into one query string."""
    obj = object_text.strip()
    cond = condition_text.strip()
    if cond:
        return f"{obj} (condition: {cond})"
    return obj


def extract_steps_and_safety(result: Dict[str, Any]) -> tuple[List[str], List[str], str]:
    """Extract step-by-step instructions, safety precautions, and action summary."""
    tool_result = result.get("tool_result") or {}
    steps: List[str] = []
    for key in ("steps", "instructions", "preparation_steps", "disposal_methods", "segregation_rules"):
        vals = tool_result.get(key)
        if isinstance(vals, list):
            for item in vals:
                if item and item not in steps:
                    steps.append(str(item))

    # Add ideas/methods/uses/facilities if present and no primary steps exist
    for key in ("repair_methods", "alternative_uses", "creative_ideas", "authorized_facilities"):
        vals = tool_result.get(key)
        if isinstance(vals, list):
            for item in vals:
                label_prefix = key.replace("_", " ").title()
                entry = f"{label_prefix}: {item}"
                if entry not in steps:
                    steps.append(entry)

    precautions: List[str] = []
    for key in ("precautions", "safety_notes", "hazards"):
        vals = tool_result.get(key)
        if isinstance(vals, list):
            for item in vals:
                if item and item not in precautions:
                    precautions.append(str(item))

    recommended_action = (
        tool_result.get("recommended_action")
        or tool_result.get("summary")
        or result.get("selected_tool_label")
        or "Clarification Required"
    )
    return steps, precautions, str(recommended_action)


def get_effective_model_name() -> str:
    """Return the selected Groq model (custom override or dropdown selection)."""
    custom = (st.session_state.get("custom_groq_model") or "").strip()
    return custom or str(st.session_state.get("groq_model") or DEFAULT_GROQ_MODEL)


def render_results_section(result: Dict[str, Any]) -> None:
    """Display the structured material analysis results cleanly."""
    st.subheader("Analysis Results")

    api_error = result.get("api_error")
    if isinstance(api_error, dict) and api_error.get("message"):
        st.warning(
            f"**Groq API Notice ({api_error.get('error_type', 'api_error')}):** "
            f"{redact_api_key(api_error['message'])} Showing safe local RAG fallback."
        )

    if result.get("needs_clarification"):
        st.info(
            f"**Clarification Needed:** {result.get('clarification_question')}\n\n"
            "Reply in the chatbot below to continue."
        )
        return

    if result.get("safety_override") or (result.get("tool_result") or {}).get("blocked"):
        st.error(
            f"⚠️ **Safety Priority Override Active** — {result.get('reason')}"
        )

    risk_level = str(result.get("risk_level", "Low"))
    risk_css = f"risk-{risk_level.lower()}" if risk_level.lower() in ("low", "medium", "high", "critical") else "risk-medium"
    steps, precautions, recommended_action = extract_steps_and_safety(result)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="rematter-card">
                <div class="rematter-card-label">Identified Object / Material</div>
                <div class="rematter-card-value">{result.get('object', 'Unknown')} · {result.get('material', 'Unknown')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="rematter-card">
                <div class="rematter-card-label">Selected Agent Tool</div>
                <div class="rematter-card-value">{result.get('selected_tool_label', 'N/A')} (<code>{result.get('selected_tool', 'N/A')}</code>)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="rematter-card">
                <div class="rematter-card-label">Safety Risk Level</div>
                <div class="rematter-card-value"><span class="risk-badge {risk_css}">{risk_level} Risk</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(f"**Recommended Action:** {recommended_action}")
    st.markdown(f"**Reason for Tool Selection:** {result.get('reason', 'N/A')}")

    left_col, right_col = st.columns(2)
    with left_col:
        with st.container(border=True):
            st.markdown("#### Step-by-Step Instructions")
            if steps:
                for step in steps:
                    st.markdown(f"- {step}")
            else:
                st.write("No specific steps returned.")
            disclaimer = (result.get("tool_result") or {}).get("facility_disclaimer")
            if disclaimer:
                st.caption(disclaimer)

    with right_col:
        with st.container(border=True):
            st.markdown("#### Safety Precautions")
            if precautions:
                for note in precautions:
                    st.markdown(f"- {note}")
            else:
                st.write("Follow standard protective handling precautions.")

    with st.expander("RAG Retrieved Sources", expanded=False):
        sources = result.get("retrieved_sources") or []
        if sources:
            for idx, src in enumerate(sources, start=1):
                st.markdown(f"{idx}. **{src}**")
        else:
            st.info("No exact local knowledge base match was found for this query.")


def render_sidebar(rag_doc_count: int) -> None:
    """Render sidebar with description, example objects, settings, and clear button."""
    with st.sidebar:
        st.markdown("## ♻️ About ReMatter AI")
        st.write(
            "ReMatter AI is an Agentic RAG-based assistant that analyzes everyday "
            "objects, materials, and substances using TF-IDF retrieval and specialized "
            "action tools while prioritizing user safety."
        )
        st.caption(f"Knowledge base loaded: **{rag_doc_count}** material documents.")

        st.divider()
        st.markdown("### Example Objects")
        st.caption("Click an example to fill the form:")
        for idx, ex in enumerate(EXAMPLE_OBJECTS):
            st.button(
                ex["label"],
                key=f"example_btn_{idx}",
                use_container_width=True,
                on_click=load_example,
                args=(ex["object"], ex["condition"]),
            )

        st.divider()
        with st.expander("Groq LLM Settings (Optional)", expanded=False):
            env_key_present = bool(get_groq_api_key())
            session_key_present = bool(get_groq_api_key(st.session_state.groq_api_key))
            if st.session_state.groq_api_key.strip():
                st.caption("API Key Status: **Session key provided** (hidden)")
            elif env_key_present:
                st.caption("API Key Status: **Loaded from `.env`** (hidden)")
            else:
                st.caption("API Key Status: **Not configured** (running local RAG mode)")

            st.text_input(
                "Session API Key Override",
                type="password",
                key="groq_api_key",
                placeholder="Optional: paste key only to override .env",
                help="Loaded automatically from GROQ_API_KEY in .env. Never stored in UI defaults or logs.",
            )

            model_options = list(TOOL_CALLING_MODELS.keys())
            st.selectbox(
                "Tool-Calling Model",
                options=model_options,
                format_func=lambda m: TOOL_CALLING_MODELS.get(m, m),
                key="groq_model",
            )
            st.text_input(
                "Custom Model ID (Optional)",
                key="custom_groq_model",
                placeholder="Leave blank to use selected model above",
            )

            active_model = get_effective_model_name()
            support_info = check_model_tool_calling_support(active_model)
            if support_info.get("supported") is False:
                st.error(support_info["message"])

            if st.button("Check Model & Connection", use_container_width=True):
                try:
                    probe_agent = get_agent(
                        api_key=st.session_state.groq_api_key,
                        model_name=active_model,
                    )
                    st.session_state.groq_check_status = probe_agent.validate_groq_setup(
                        verify_live=session_key_present
                    )
                except Exception as exc:
                    st.session_state.groq_check_status = {
                        "ok": False,
                        "message": redact_api_key(str(exc)),
                    }

            status = st.session_state.get("groq_check_status")
            if isinstance(status, dict):
                if status.get("ok"):
                    st.success(status["message"])
                else:
                    st.warning(status.get("message", "Could not verify Groq setup."))

        st.button(
            "Clear Conversation",
            key="clear_conversation_btn",
            use_container_width=True,
            on_click=clear_conversation,
        )


def run_analysis(agent: ReMatterAgent, query: str, mode: str, manual_tool: str) -> Dict[str, Any]:
    """Dispatch analysis to the selected agent mode."""
    if mode == "Automatic Agent Mode":
        return agent.run_automatic_mode(query, chat_history=st.session_state.chat_history)
    return agent.run_manual_mode(query, selected_tool=manual_tool)


def main() -> None:
    st.set_page_config(
        page_title="ReMatter AI | Intelligent Material Assistant",
        page_icon="♻️",
        layout="wide",
    )
    inject_green_theme_css()
    init_session_state()

    try:
        rag_engine = get_rag_engine()
        rag_doc_count = len(rag_engine.documents)
    except Exception as exc:
        st.error(f"Failed to initialize RAG knowledge base: {exc}")
        return

    render_sidebar(rag_doc_count)

    # 1. Header
    st.markdown(
        """
        <div class="rematter-header">
            <h1>♻️ ReMatter AI</h1>
            <p>Intelligent Material Decision &amp; Action Assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Operating mode selection
    with st.container(border=True):
        mode = st.radio(
            "Operating Mode",
            options=["Automatic Agent Mode", "Manual Tool Selection Mode"],
            horizontal=True,
            key="operating_mode",
            help="Automatic lets the AI Agent pick the best tool. Manual lets you choose one of the 6 tools directly.",
        )

        # 3 & 4. Object and Condition inputs
        col_obj, col_cond = st.columns([1.2, 1.0])
        with col_obj:
            object_text = st.text_input(
                "Object, Material, or Substance",
                key="object_input",
                placeholder="e.g., Plastic PET bottle, wooden chair, swollen phone battery, old cotton shirt...",
            )
        with col_cond:
            condition_text = st.text_input(
                "Condition (Optional)",
                key="condition_input",
                placeholder="e.g., broken, clean, greasy, swollen, torn sleeve...",
            )

        # 5. Manual tool selection (always visible; active in Manual Mode)
        is_manual_mode = mode == "Manual Tool Selection Mode"
        selected_manual_tool = st.selectbox(
            "Manual Tool Selection (Active in Manual Mode)",
            options=AVAILABLE_TOOLS,
            key="manual_tool",
            disabled=not is_manual_mode,
            help=(
                "Choose a specialized tool to run directly. Safety restrictions still override unsafe requests."
                if is_manual_mode
                else "Switch Operating Mode above to 'Manual Tool Selection Mode' to enable manual tool selection."
            ),
        )
        if not is_manual_mode:
            st.caption("Tip: Select **Manual Tool Selection Mode** above to unlock the 6 manual tools.")

        # 6. Submit button
        analyze_clicked = st.button("Analyse Material", type="primary", use_container_width=True)

    try:
        agent = get_agent(
            api_key=st.session_state.groq_api_key,
            model_name=get_effective_model_name(),
        )
    except Exception as exc:
        st.error(f"Failed to initialize ReMatter Agent: {redact_api_key(str(exc))}")
        return

    if analyze_clicked:
        if not object_text.strip():
            st.warning("Please enter an object, material, or substance before clicking Analyse Material.")
        else:
            query = build_query_text(object_text, condition_text)
            with st.spinner("Analyzing material with RAG & ReMatter Agent..."):
                try:
                    result = run_analysis(agent, query, mode, selected_manual_tool)
                    st.session_state.last_result = result
                    st.session_state.chat_history.append({"role": "user", "content": query})
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": result["final_answer"]}
                    )
                except ValueError as exc:
                    st.warning(redact_api_key(str(exc)))
                except Exception as exc:
                    st.error(f"An unexpected error occurred during analysis: {redact_api_key(str(exc))}")

    # 7. Structured Results display
    if st.session_state.last_result is not None:
        st.divider()
        render_results_section(st.session_state.last_result)

    # 8. Follow-up Chatbot Section
    st.divider()
    st.subheader("Material Assistant Chatbot")
    st.caption(
        "Ask follow-up questions about the selected object, safety precautions, "
        "or the generated action plan—or answer clarification questions here."
    )

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    follow_up = st.chat_input("Ask a follow-up question about this material or action plan...")
    if follow_up:
        cleaned_follow_up = follow_up.strip()
        if not cleaned_follow_up:
            st.warning("Please enter a non-empty message.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": cleaned_follow_up})
            with st.chat_message("user"):
                st.markdown(cleaned_follow_up)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        # Follow-up questions & clarification answers route through Automatic Agent Mode
                        # with chat_history context so the active object and action plan stay anchored.
                        follow_up_result = agent.run_automatic_mode(
                            cleaned_follow_up,
                            chat_history=st.session_state.chat_history,
                        )
                        st.session_state.last_result = follow_up_result
                        reply_text = follow_up_result["final_answer"]
                        st.markdown(reply_text)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": reply_text}
                        )
                        st.rerun()
                    except Exception as exc:
                        err_msg = f"Could not process follow-up question: {redact_api_key(str(exc))}"
                        st.error(err_msg)


if __name__ == "__main__":
    main()
