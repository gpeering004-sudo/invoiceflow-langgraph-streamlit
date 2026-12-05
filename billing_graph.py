"""
billing_graph.py - LangGraph workflow for Billing, Invoice Processing & Dispute Automation.

Demonstrates all Mission 6 LangGraph concepts in a production-style billing domain:
1. AI Routing & Structured Extraction (Pydantic + with_structured_output)
2. Parallel Execution (3 concurrent verification checks: ledger, PO/contract, risk)
3. Self-Critique Rewrite Loop (draft -> review -> conditional rewrite up to MAX_REWRITES)
4. Human-in-the-Loop Approval (interrupt + Command(resume=...)) above AUTO_LIMIT
5. Thread-scoped Checkpointing (MemorySaver)
"""

from __future__ import annotations

import operator
import os
import time
from typing import Annotated, Literal
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from models import get_model, which_provider


AUTO_LIMIT = 5000
PASS_MARK = 7
MAX_REWRITES = 2


class BillingIntake(BaseModel):
    """Structured extraction and routing classification for a billing/invoice message."""
    intent: Literal["invoice_processing", "billing_dispute", "credit_memo", "general_inquiry"] = Field(
        description="Primary workflow route for this request"
    )
    party_name: str = Field(
        default="Unknown",
        description="Vendor or customer name mentioned, or 'Unknown' if not specified",
    )
    invoice_id: str = Field(
        default="N/A",
        description="Invoice or PO number if mentioned, otherwise 'N/A'",
    )
    amount: float = Field(
        default=0.0,
        description="Total monetary amount as a number (0 if none mentioned)",
    )
    currency: str = Field(
        default="INR",
        description="Currency code or symbol, e.g. INR, USD, EUR",
    )
    summary: str = Field(
        description="Concise one-sentence summary of the billing request"
    )


class DraftReview(BaseModel):
    """Quality review of the drafted billing/invoice response."""
    score: int = Field(description="Quality score from 1 to 10")
    critique: str = Field(description="One short sentence on what to improve or why it passes")


class BillingState(TypedDict):
    user_input: str
    auto_limit: float
    intent: str
    party_name: str
    invoice_id: str
    amount: float
    currency: str
    summary: str
    checks: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]
    draft: str
    score: int
    critique: str
    rewrites: Annotated[int, operator.add]
    decision: str
    reviewer_note: str
    outcome: str


def _build_llm():
    return get_model(temperature=0.0, max_tokens=450)


def intake_triage(state: BillingState) -> dict:
    """Classify the billing request and extract structured invoice/dispute fields."""
    llm = _build_llm()
    triager = llm.with_structured_output(BillingIntake)
    result: BillingIntake = triager.invoke(
        "You are a billing and invoice operations triage agent.\n"
        "Classify the user's message into one of: invoice_processing, billing_dispute, "
        "credit_memo, or general_inquiry.\n"
        "Extract party_name, invoice_id, numeric amount, currency (default INR if ₹ or Rs), "
        "and a one-sentence summary.\n\n"
        f"Message: {state['user_input']}"
    )
    return {
        "intent": result.intent,
        "party_name": result.party_name,
        "invoice_id": result.invoice_id,
        "amount": float(result.amount),
        "currency": result.currency,
        "summary": result.summary,
        "trace": [
            {
                "node": "intake_triage",
                "label": f"Triage & extract ({result.intent})",
                "detail": (
                    f"**Party:** {result.party_name} | **Invoice:** {result.invoice_id} | "
                    f"**Amount:** {result.currency} {result.amount:,.2f}\n\n{result.summary}"
                ),
            }
        ],
    }


def route_after_triage(state: BillingState) -> str:
    """Send general inquiries straight to quick answer; transactional cases to parallel checks."""
    if state["intent"] == "general_inquiry":
        return "answer_inquiry"
    return "parallel_checks"


def answer_inquiry(state: BillingState) -> dict:
    """Handle general billing policy or status questions without running payment checks."""
    llm = _build_llm()
    reply = llm.invoke(
        "You are InvoiceFlow AI, a helpful billing and invoice processing assistant.\n"
        f"Current auto-approval limit is {state['currency']} {state['auto_limit']:,.0f}.\n"
        "Answer the user's billing question clearly and concisely.\n\n"
        f"Question: {state['user_input']}"
    )
    text = reply.content.strip()
    return {
        "draft": text,
        "outcome": text,
        "trace": [
            {
                "node": "answer_inquiry",
                "label": "Answered general billing inquiry",
                "detail": "Routed directly to Q&A without payment/ledger checks.",
            }
        ],
    }


def check_ledger(state: BillingState) -> dict:
    """Parallel branch 1: check payment ledger & duplicate invoice records."""
    time.sleep(0.6)
    if state["intent"] == "billing_dispute":
        finding = f"Ledger check: duplicate/disputed transaction located for {state['invoice_id']}."
    else:
        finding = f"Ledger check: no duplicate posting found for {state['invoice_id']}."
    return {
        "checks": [finding],
        "trace": [{"node": "check_ledger", "label": "Ledger & duplicate check", "detail": finding}],
    }


def check_po_contract(state: BillingState) -> dict:
    """Parallel branch 2: verify PO / contract terms & tax compliance."""
    time.sleep(0.6)
    finding = (
        f"PO & tax check: rate and tax structure verified for {state['party_name']} "
        f"({state['currency']} {state['amount']:,.2f})."
    )
    return {
        "checks": [finding],
        "trace": [{"node": "check_po_contract", "label": "PO & tax compliance check", "detail": finding}],
    }


def check_risk_compliance(state: BillingState) -> dict:
    """Parallel branch 3: evaluate vendor/account risk & anomaly score."""
    time.sleep(0.6)
    high = state["amount"] > state["auto_limit"] * 3
    finding = (
        "Risk check: elevated amount — manual sign-off recommended."
        if high
        else "Risk check: vendor/account risk score is low (0.12 / 1.00)."
    )
    return {
        "checks": [finding],
        "trace": [{"node": "check_risk_compliance", "label": "Risk & fraud screening", "detail": finding}],
    }


def draft_response(state: BillingState) -> dict:
    """Draft a clear, empathetic, audit-ready billing response or settlement memo."""
    llm = _build_llm()
    checks_text = "\n".join(f"- {c}" for c in state.get("checks", []))
    prompt = (
        "You are InvoiceFlow AI, a professional billing and invoice operations specialist.\n"
        "Write a concise, clear 2-3 sentence response to the stakeholder summarizing the action.\n"
        f"Intent: {state['intent']}\n"
        f"Party: {state['party_name']}\n"
        f"Invoice ID: {state['invoice_id']}\n"
        f"Amount: {state['currency']} {state['amount']:,.2f}\n"
        f"Verification checks:\n{checks_text}\n"
        f"Original request: {state['user_input']}\n"
    )
    if state.get("critique"):
        prompt += f"\nImprove upon the previous draft based on this critique: {state['critique']}"

    reply = llm.invoke(prompt)
    draft_text = reply.content.strip()
    attempt = state.get("rewrites", 0) + 1
    return {
        "draft": draft_text,
        "rewrites": 1,
        "trace": [
            {
                "node": "draft_response",
                "label": f"Drafted response (attempt {attempt})",
                "detail": draft_text,
            }
        ],
    }


def review_response(state: BillingState) -> dict:
    """Score the drafted response for clarity, accuracy, and professionalism."""
    llm = _build_llm()
    reviewer = llm.with_structured_output(DraftReview)
    result: DraftReview = reviewer.invoke(
        "Score this billing/invoice response from 1 to 10 on clarity, completeness, "
        "(mentions invoice/amount/next step), and professional tone.\n\n"
        f"Draft:\n{state['draft']}"
    )
    return {
        "score": result.score,
        "critique": result.critique,
        "trace": [
            {
                "node": "review_response",
                "label": f"Quality review (score {result.score}/10)",
                "detail": result.critique,
            }
        ],
    }


def should_rewrite(state: BillingState) -> str:
    """Cycle back to draft_response if quality is below PASS_MARK and retries remain."""
    if state["score"] >= PASS_MARK or state["rewrites"] >= MAX_REWRITES:
        return "ready"
    return "rewrite"


def approval_gate(state: BillingState) -> dict:
    """Pass-through gate node before conditional human-in-the-loop routing."""
    return {}


def needs_human_approval(state: BillingState) -> str:
    """Route amounts above auto_limit to human_approval; otherwise auto_settle."""
    if state["amount"] > state["auto_limit"]:
        return "human_approval"
    return "auto_settle"


def human_approval(state: BillingState) -> dict:
    """Pause the graph via LangGraph interrupt() and wait for a human Approve/Reject decision."""
    payload = {
        "question": "Approve this billing/invoice action?",
        "intent": state["intent"],
        "party_name": state["party_name"],
        "invoice_id": state["invoice_id"],
        "amount": state["amount"],
        "currency": state["currency"],
        "checks": state["checks"],
        "draft": state["draft"],
    }
    resume_value = interrupt(payload)
    if isinstance(resume_value, dict):
        decision = resume_value.get("decision", "reject")
        note = resume_value.get("note", "")
    else:
        decision = str(resume_value)
        note = ""

    return {
        "decision": decision,
        "reviewer_note": note,
        "trace": [
            {
                "node": "human_approval",
                "label": f"Human reviewer decided: {decision.upper()}",
                "detail": note if note else f"Reviewer selected '{decision}'.",
            }
        ],
    }


def route_after_human(state: BillingState) -> str:
    if state.get("decision") == "approve":
        return "auto_settle"
    return "reject_case"


def auto_settle(state: BillingState) -> dict:
    """Finalize and record the approved/auto-settled billing action."""
    verb = "Refund/credit issued" if state["intent"] in ("billing_dispute", "credit_memo") else "Invoice approved for payment"
    outcome = f"{verb}: {state['currency']} {state['amount']:,.2f} (Invoice {state['invoice_id']} — {state['party_name']})."
    return {
        "outcome": outcome,
        "trace": [{"node": "auto_settle", "label": "Settled & posted to ledger", "detail": outcome}],
    }


def reject_case(state: BillingState) -> dict:
    """Close the case as rejected after human review."""
    note = state.get("reviewer_note", "")
    outcome = f"Rejected after human review (Invoice {state['invoice_id']} — {state['currency']} {state['amount']:,.2f})."
    if note:
        outcome += f" Note: {note}"
    return {
        "outcome": outcome,
        "trace": [{"node": "reject_case", "label": "Case rejected", "detail": outcome}],
    }


def create_compiled_graph():
    """Build and compile the complete Billing & Invoice LangGraph with MemorySaver."""
    builder = StateGraph(BillingState)

    def parallel_dispatch(state: BillingState) -> dict:
        return {}

    builder.add_node("intake_triage", intake_triage)
    builder.add_node("answer_inquiry", answer_inquiry)
    builder.add_node("parallel_dispatch", parallel_dispatch)
    builder.add_node("check_ledger", check_ledger)
    builder.add_node("check_po_contract", check_po_contract)
    builder.add_node("check_risk_compliance", check_risk_compliance)
    builder.add_node("draft_response", draft_response)
    builder.add_node("review_response", review_response)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("human_approval", human_approval)
    builder.add_node("auto_settle", auto_settle)
    builder.add_node("reject_case", reject_case)

    builder.add_edge(START, "intake_triage")
    builder.add_conditional_edges(
        "intake_triage",
        route_after_triage,
        {
            "answer_inquiry": "answer_inquiry",
            "parallel_checks": "parallel_dispatch",
        },
    )
    builder.add_edge("answer_inquiry", END)

    # Parallel fan-out
    builder.add_edge("parallel_dispatch", "check_ledger")
    builder.add_edge("parallel_dispatch", "check_po_contract")
    builder.add_edge("parallel_dispatch", "check_risk_compliance")

    # Parallel fan-in
    builder.add_edge("check_ledger", "draft_response")
    builder.add_edge("check_po_contract", "draft_response")
    builder.add_edge("check_risk_compliance", "draft_response")

    # Self-critique loop
    builder.add_edge("draft_response", "review_response")
    builder.add_conditional_edges(
        "review_response",
        should_rewrite,
        {
            "rewrite": "draft_response",
            "ready": "approval_gate",
        },
    )

    # Human-in-the-loop gate
    builder.add_conditional_edges(
        "approval_gate",
        needs_human_approval,
        {
            "human_approval": "human_approval",
            "auto_settle": "auto_settle",
        },
    )
    builder.add_conditional_edges(
        "human_approval",
        route_after_human,
        {
            "auto_settle": "auto_settle",
            "reject_case": "reject_case",
        },
    )
    builder.add_edge("auto_settle", END)
    builder.add_edge("reject_case", END)

    return builder.compile(checkpointer=MemorySaver())


def make_initial_state(user_input: str, auto_limit: float = AUTO_LIMIT) -> BillingState:
    return {
        "user_input": user_input,
        "auto_limit": float(auto_limit),
        "intent": "",
        "party_name": "",
        "invoice_id": "",
        "amount": 0.0,
        "currency": "INR",
        "summary": "",
        "checks": [],
        "trace": [],
        "draft": "",
        "score": 0,
        "critique": "",
        "rewrites": 0,
        "decision": "",
        "reviewer_note": "",
        "outcome": "",
    }


def run_billing_turn(graph, user_input: str, thread_id: str, auto_limit: float = AUTO_LIMIT) -> dict:
    """Invoke the billing graph for a new case/message."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(make_initial_state(user_input, auto_limit), config)


def resume_billing_turn(graph, thread_id: str, decision: str, note: str = "") -> dict:
    """Resume a paused graph from its checkpoint with the human reviewer's decision."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"decision": decision, "note": note}), config)


def provider_status() -> str:
    return which_provider()
