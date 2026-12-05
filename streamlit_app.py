"""
streamlit_app.py - InvoiceFlow AI: Billing, Invoice Processing & Dispute Agent

Built with Streamlit + LangGraph. Supports local .env and Streamlit Cloud st.secrets.
"""

from __future__ import annotations

import os
import time
import uuid

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="InvoiceFlow AI — Billing & invoice agent",
    page_icon=":material/receipt_long:",
    layout="wide",
)


def _sync_secrets_to_env() -> None:
    """Load .env locally and mirror Streamlit Cloud st.secrets into os.environ."""
    load_dotenv(override=False)
    for key in ("GROQ_API_KEY", "DEEPSEEK_API_KEY"):
        if not os.environ.get(key):
            try:
                val = st.secrets.get(key, "")
                if isinstance(val, str) and val.strip():
                    os.environ[key] = val.strip()
            except Exception:
                pass


_sync_secrets_to_env()

from billing_graph import (  # noqa: E402
    AUTO_LIMIT,
    create_compiled_graph,
    provider_status,
    resume_billing_turn,
    run_billing_turn,
)


@st.cache_resource
def get_graph():
    """Compile and cache the LangGraph workflow + MemorySaver across reruns."""
    return create_compiled_graph()


@st.cache_data(ttl="1h")
def get_mermaid_diagram() -> str:
    """Return the Mermaid definition of the compiled LangGraph workflow."""
    graph = get_graph()
    return graph.get_graph().draw_mermaid()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
chats: dict[str, list[dict]] = st.session_state.setdefault("chats", {})
open_id: str = st.session_state.setdefault("chat_id", uuid.uuid4().hex)
messages: list[dict] = chats.setdefault(open_id, [])
st.session_state.setdefault("auto_limit", AUTO_LIMIT)
st.session_state.setdefault("cases_log", [])  # Summary ledger of processed cases


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    if chats[st.session_state.chat_id]:
        st.session_state.chat_id = uuid.uuid4().hex


def _record_case(result: dict, status_label: str) -> None:
    """Append or update a summary row in the session case ledger."""
    invoice_id = result.get("invoice_id") or "N/A"
    party = result.get("party_name") or "Unknown"
    amount = float(result.get("amount") or 0.0)
    currency = result.get("currency") or "INR"
    intent = result.get("intent") or "general_inquiry"
    st.session_state.cases_log.append(
        {
            "Invoice": invoice_id,
            "Party": party,
            "Intent": intent,
            "Amount": f"{currency} {amount:,.2f}",
            "Status": status_label,
        }
    )


def _render_steps(steps: list[dict], seconds: float) -> None:
    """Render LangGraph node execution trace using compact + step status containers."""
    if not steps:
        return
    s = max(1, round(seconds))
    label = f"Ran {len(steps)} workflow step{'s' if len(steps) != 1 else ''} in {s}s"
    with st.status(label, type="compact", state="complete"):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def _handle_human_decision(msg: dict, decision: str, note: str) -> None:
    """Resume the checkpointed LangGraph thread with Approve or Reject."""
    graph = get_graph()
    thread_id = msg["thread_id"]
    t0 = time.time()
    result = resume_billing_turn(graph, thread_id=thread_id, decision=decision, note=note)
    elapsed = time.time() - t0

    msg["pending_approval"] = False
    msg["approval_payload"] = None
    msg["steps"] = result.get("trace", msg.get("steps", []))
    msg["seconds"] = msg.get("seconds", 0.0) + elapsed

    outcome = result.get("outcome", "Completed.")
    draft = result.get("draft", "")
    if decision == "approve":
        msg["content"] = f"**Approved and settled**\n\n{outcome}\n\n**Final message:**\n> {draft}"
        _record_case(result, "Approved")
    else:
        msg["content"] = f"**Rejected**\n\n{outcome}"
        _record_case(result, "Rejected")


# ---------------------------------------------------------------------------
# Sidebar: cases, configuration, workflow map
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("InvoiceFlow AI")
    st.caption("LangGraph billing & invoice automation")

    st.button(
        "New case",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )

    with st.container(border=True):
        active_provider = provider_status()
        if active_provider == "none":
            st.warning("No API key configured", icon=":material/key:")
            temp_key = st.text_input(
                "Groq API key",
                type="password",
                placeholder="gsk_...",
                help="Stored only for this session. For deployment, set GROQ_API_KEY in Streamlit secrets.",
            )
            if temp_key.strip():
                os.environ["GROQ_API_KEY"] = temp_key.strip()
                st.rerun()
        else:
            st.caption(f"Model provider: **{active_provider}**")

        st.session_state.auto_limit = st.number_input(
            "Auto-approval limit",
            min_value=0,
            max_value=500000,
            value=int(st.session_state.auto_limit),
            step=500,
            help="Cases above this amount pause for human approval via LangGraph interrupt().",
        )

    st.caption("Recent cases")
    with st.container(gap=None):
        for cid, chat in reversed(list(chats.items())):
            if not chat:
                continue
            label = chat[0]["content"][:44]
            st.button(
                f"**{label}**" if cid == open_id else label,
                type="tertiary",
                wrap=False,
                key=f"chat_{cid}",
                on_click=open_chat,
                args=(cid,),
            )

    workflow_exp = st.expander("Workflow graph", icon=":material/account_tree:", on_change="rerun")
    if workflow_exp.open:
        with workflow_exp:
            st.caption("Compiled LangGraph topology (routing, parallel checks, rewrite loop, human interrupt):")
            st.code(get_mermaid_diagram(), language="mermaid")


# ---------------------------------------------------------------------------
# Main header & KPI strip
# ---------------------------------------------------------------------------
st.header("Billing & invoice processing desk")
st.caption(
    "AI triage, parallel ledger/PO/risk checks, self-critique rewrite loop, "
    "and human-in-the-loop approval powered by LangGraph."
)

total_cases = len(st.session_state.cases_log)
pending_count = sum(
    1 for chat in chats.values() for m in chat if m.get("pending_approval")
)
settled_count = sum(
    1 for row in st.session_state.cases_log if row["Status"] in ("Auto-settled", "Approved")
)

k1, k2, k3 = st.columns(3)
k1.metric("Cases processed", total_cases, border=True, height="stretch")
k2.metric("Settled / approved", settled_count, border=True, height="stretch")
k3.metric("Pending approval", pending_count, border=True, height="stretch")

if st.session_state.cases_log:
    ledger_exp = st.expander("Session case ledger", icon=":material/table_chart:", on_change="rerun")
    if ledger_exp.open:
        with ledger_exp:
            st.dataframe(
                st.session_state.cases_log,
                alt="Summary table of billing and invoice cases processed in this session",
            )


# ---------------------------------------------------------------------------
# Chat history rendering
# ---------------------------------------------------------------------------
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("steps"):
            _render_steps(msg["steps"], msg.get("seconds", 1.0))
        st.markdown(msg["content"])

        if msg.get("pending_approval") and msg.get("approval_payload"):
            req = msg["approval_payload"]
            with st.container(border=True):
                st.subheader("Human approval required")
                st.caption(
                    f"Amount **{req['currency']} {req['amount']:,.2f}** exceeds the "
                    f"auto-approval limit of **{req['currency']} {st.session_state.auto_limit:,.0f}**."
                )
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**Party:** {req['party_name']}")
                c2.markdown(f"**Invoice:** {req['invoice_id']}")
                c3.markdown(f"**Intent:** {req['intent']}")

                if req.get("checks"):
                    st.markdown("**Parallel verification checks:**")
                    for chk in req["checks"]:
                        st.markdown(f"- {chk}")

                st.text_area(
                    "Draft customer/vendor response",
                    value=req["draft"],
                    disabled=True,
                    key=f"draft_preview_{msg['id']}",
                )
                note = st.text_input(
                    "Reviewer note (optional)",
                    placeholder="Add an audit note before approving or rejecting",
                    key=f"note_{msg['id']}",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Approve",
                        type="primary",
                        icon=":material/check_circle:",
                        key=f"approve_{msg['id']}",
                    ):
                        _handle_human_decision(msg, "approve", note)
                        st.rerun()
                    if st.button(
                        "Reject",
                        icon=":material/cancel:",
                        key=f"reject_{msg['id']}",
                    ):
                        _handle_human_decision(msg, "reject", note)
                        st.rerun()


# ---------------------------------------------------------------------------
# Starter suggestions & chat input
# ---------------------------------------------------------------------------
SUGGESTIONS = {
    ":blue[:material/receipt:] Small invoice (auto-settle)": (
        "Process vendor invoice INV-2026-104 from Acme Cloud for ₹3,200 (PO-889, 18% GST included)."
    ),
    ":orange[:material/gavel:] Large invoice (human approval)": (
        "Process urgent invoice INV-2026-209 from Apex Logistics for ₹24,500 for Q4 freight."
    ),
    ":red[:material/report:] Duplicate charge dispute": (
        "Customer Priya Sharma reports a duplicate charge of ₹8,500 on invoice INV-2026-077 for her annual plan."
    ),
    ":green[:material/help:] Billing policy question": (
        "What is our current auto-approval threshold and how are duplicate invoices checked?"
    ),
}

prompt = st.chat_input(
    "Paste an invoice, describe a billing dispute, or ask a billing question...",
    submit_mode="disable",
)

if not messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try a sample billing case",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"suggestions_{open_id}",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()


# ---------------------------------------------------------------------------
# Process new user prompt through LangGraph
# ---------------------------------------------------------------------------
if prompt:
    if provider_status() == "none":
        st.error(
            "No LLM API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` in the sidebar "
            "or in `.streamlit/secrets.toml`.",
            icon=":material/error:",
        )
        st.stop()

    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    thread_id = f"case-{open_id}-{len(messages)}"
    graph = get_graph()

    with st.chat_message("assistant"):
        with st.status(":shimmer[Running LangGraph billing workflow...]", type="compact") as status_box:
            t0 = time.time()
            result = run_billing_turn(
                graph,
                user_input=prompt,
                thread_id=thread_id,
                auto_limit=float(st.session_state.auto_limit),
            )
            elapsed = time.time() - t0
            steps = result.get("trace", [])
            for step in steps:
                step_box = status_box.status(step["label"], type="step", state="complete")
                step_box.markdown(step["detail"])
            status_box.update(
                label=f"Ran {len(steps)} workflow steps in {max(1, round(elapsed))}s",
                state="complete",
            )

        if "__interrupt__" in result:
            req = result["__interrupt__"][0].value
            assistant_text = (
                f"Workflow paused at **human approval** for invoice **{req['invoice_id']}** "
                f"({req['currency']} {req['amount']:,.2f}). Review the details below and choose **Approve** or **Reject**."
            )
            msg_record = {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": assistant_text,
                "steps": steps,
                "seconds": elapsed,
                "pending_approval": True,
                "approval_payload": req,
                "thread_id": thread_id,
            }
        else:
            outcome = result.get("outcome", "")
            draft = result.get("draft", "")
            if result.get("intent") == "general_inquiry":
                assistant_text = outcome
            else:
                assistant_text = f"**{outcome}**\n\n**Response:**\n> {draft}"
                _record_case(result, "Auto-settled")

            msg_record = {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": assistant_text,
                "steps": steps,
                "seconds": elapsed,
                "pending_approval": False,
            }

        messages.append(msg_record)
        chats[open_id] = chats.pop(open_id)
        st.rerun()
