"""LangGraph multi-agent workflow for CareBridge Patient Management."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from carebridge.config import get_groq_model, invoke_with_backoff, structured_model
from carebridge.data import get_patient_record
from carebridge.tools import (
    calculate_readmission_risk,
    check_drug_interactions,
    check_insurance_and_support_programs,
    check_renal_dosing_and_allergies,
    find_clinic_slots,
    get_condition_education_sheet,
    get_patient_language_and_literacy_profile,
    lookup_patient_vitals_labs,
)

MAX_REVISIONS = 1
SPECIALIST_KEYS = Literal["triage", "pharmacy", "scheduling", "education"]


# ---------------------------------------------------------------------------
# Structured Output Schemas (enforced via Groq json_schema + strict=True)
# ---------------------------------------------------------------------------
class IntakeDecision(BaseModel):
    acuity: Literal["routine_outpatient", "complex_discharge", "urgent_escalation"] = Field(
        description="Overall care transition acuity tier."
    )
    rationale: str = Field(description="One concise sentence explaining the acuity tier.")
    focus_priorities: list[str] = Field(
        description="2 to 4 top clinical/operational priorities for this patient."
    )


class SpecialistAssignment(BaseModel):
    specialist: SPECIALIST_KEYS = Field(
        description="Which specialist team runs this slice."
    )
    objective: str = Field(
        description="Specific, actionable 1-sentence focus for this specialist."
    )


class CarePlan(BaseModel):
    assignments: list[SpecialistAssignment] = Field(
        description="3 or 4 targeted specialist assignments to execute in parallel."
    )


class CheckerVerdict(BaseModel):
    passed: bool = Field(
        description="True only if there are no critical safety gaps, missing alerts, or contradictions."
    )
    severity: Literal["PASS", "MINOR_GAP", "CRITICAL_SAFETY_ISSUE"] = Field(
        description="Overall review severity."
    )
    findings: str = Field(
        description="Specific issues to fix (1-2 sentences), or 'No issues found.'"
    )


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class CareState(TypedDict):
    patient_id: str
    patient_snapshot: str
    care_request: str
    acuity: str
    intake_rationale: str
    focus_priorities: list[str]
    assignments: list[dict[str, str]]
    specialist_outputs: Annotated[list[dict[str, Any]], operator.add]
    care_packet: str
    review_votes: Annotated[list[dict[str, Any]], operator.add]
    review_passed: bool
    review_notes: str
    revisions: int
    trace: Annotated[list[dict[str, Any]], operator.add]


class SpecialistSliceState(TypedDict):
    patient_id: str
    care_request: str
    acuity: str
    specialist: str
    objective: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_patient_snapshot(rec: dict[str, Any]) -> str:
    """Build a compact text snapshot of the patient's chart."""
    vitals = ", ".join(f"{k}={v}" for k, v in rec.get("vitals", {}).items())
    labs = ", ".join(f"{k}={v}" for k, v in rec.get("labs", {}).items())
    meds = "; ".join(rec.get("medications", []))
    return (
        f"Patient ID: {rec['patient_id']} | {rec['name']} ({rec['age']}y {rec['sex']})\n"
        f"Setting: {rec['care_setting']}\n"
        f"Diagnoses: {', '.join(rec.get('primary_diagnoses', []))}\n"
        f"Allergies: {', '.join(rec.get('allergies', []))}\n"
        f"Vitals: {vitals}\n"
        f"Labs: {labs}\n"
        f"Active Meds: {meds}\n"
        f"Insurance: {rec.get('insurance_plan', 'Unknown')}\n"
        f"Language/Caregiver: {rec.get('preferred_language', 'English')}"
    )


def _extract_called_tools(messages: list[Any]) -> list[str]:
    called: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = tc.get("name")
                if name and name not in called:
                    called.append(name)
    return called


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------
def build_carebridge_graph():
    """Construct and compile the CareBridge multi-agent LangGraph workflow."""
    fast_model = get_groq_model(temperature=0.0, max_tokens=220, reasoning_effort="low", reasoning_pad=280)
    specialist_model = get_groq_model(temperature=0.0, max_tokens=320, reasoning_effort="low", reasoning_pad=280)
    assembler_model = get_groq_model(temperature=0.0, max_tokens=1350, reasoning_effort="low", reasoning_pad=350)

    router_llm = structured_model(fast_model, IntakeDecision)
    orchestrator_llm = structured_model(fast_model, CarePlan)
    checker_llm = structured_model(fast_model, CheckerVerdict)

    # Level 2: Four specialized tool-equipped ReAct agents (context + tool isolation)
    triage_agent = create_agent(
        model=specialist_model,
        tools=[lookup_patient_vitals_labs, calculate_readmission_risk],
        system_prompt=(
            "You are the Clinical Triage & Risk Specialist. Call lookup_patient_vitals_labs and "
            "calculate_readmission_risk for the patient_id, then reply in 3-4 concise bullets "
            "covering acuity, abnormal vitals/labs, risk score, and immediate red flags."
        ),
    )

    pharmacy_agent = create_agent(
        model=specialist_model,
        tools=[check_drug_interactions, check_renal_dosing_and_allergies],
        system_prompt=(
            "You are the Clinical Pharmacist Specialist. Call check_drug_interactions and "
            "check_renal_dosing_and_allergies for the patient_id, then reply in 3-4 concise bullets "
            "listing critical interactions, renal/lab adjustments, allergy guardrails, and exact med actions."
        ),
    )

    scheduling_agent = create_agent(
        model=specialist_model,
        tools=[find_clinic_slots, check_insurance_and_support_programs],
        system_prompt=(
            "You are the Care Scheduling & Resource Navigator. Call check_insurance_and_support_programs "
            "for the patient_id and find_clinic_slots for needed specialties/labs/rehab, then reply in "
            "3-4 concise bullets with exact follow-up slots and covered programs."
        ),
    )

    education_agent = create_agent(
        model=specialist_model,
        tools=[get_patient_language_and_literacy_profile, get_condition_education_sheet],
        system_prompt=(
            "You are the Patient Education & Adherence Specialist. Call get_patient_language_and_literacy_profile "
            "for the patient_id and get_condition_education_sheet for the patient's main conditions, then reply "
            "in 3-4 concise plain-language bullets covering daily care and ER warning signs."
        ),
    )

    SPECIALIST_AGENTS = {
        "triage": ("Clinical Triage & Risk Specialist", triage_agent),
        "pharmacy": ("Clinical Pharmacist (Med-Rec)", pharmacy_agent),
        "scheduling": ("Care Scheduling & Resource Navigator", scheduling_agent),
        "education": ("Patient Education & Adherence Coach", education_agent),
    }

    # --- Node 1: Intake Router (Pattern: Router / Decision Step) ---
    def intake_router(state: CareState):
        t0 = time.perf_counter()
        decision: IntakeDecision = invoke_with_backoff(
            router_llm.invoke,
            "Classify this patient care-management request into an acuity tier and 2-4 priorities.\n\n"
            f"Patient Snapshot:\n{state['patient_snapshot']}\n\n"
            f"Care Request:\n{state['care_request']}",
        )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "acuity": decision.acuity,
            "intake_rationale": decision.rationale,
            "focus_priorities": decision.focus_priorities,
            "trace": [
                {
                    "stage": "1. Intake Router",
                    "agent": "Intake Triage Router",
                    "status": decision.acuity.upper(),
                    "elapsed_s": elapsed,
                    "detail": f"{decision.rationale} | Priorities: {', '.join(decision.focus_priorities)}",
                    "tools": [],
                }
            ],
        }

    # --- Node 2: Care Orchestrator (Pattern: Orchestrator + Workers) ---
    def care_orchestrator(state: CareState):
        t0 = time.perf_counter()
        plan: CarePlan = invoke_with_backoff(
            orchestrator_llm.invoke,
            "Break this patient case into parallel specialist assignments across: "
            "'triage', 'pharmacy', 'scheduling', and 'education'. Use each key at most once.\n\n"
            f"Acuity: {state['acuity']} | Priorities: {', '.join(state['focus_priorities'])}\n"
            f"Patient Snapshot:\n{state['patient_snapshot']}\n\n"
            f"Care Request:\n{state['care_request']}",
        )
        seen: set[str] = set()
        assignments = []
        for item in plan.assignments:
            if item.specialist not in seen:
                seen.add(item.specialist)
                assignments.append(item.model_dump())

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "assignments": assignments,
            "trace": [
                {
                    "stage": "2. Care Orchestrator",
                    "agent": "Care Transition Orchestrator",
                    "status": f"DISPATCHED {len(assignments)} PARALLEL SPECIALISTS",
                    "elapsed_s": elapsed,
                    "detail": "Fan-out via LangGraph Send -> " + ", ".join(a["specialist"] for a in assignments),
                    "tools": [],
                }
            ],
        }

    # --- Conditional Fan-Out: Send(...) to run specialists in parallel ---
    def dispatch_specialists(state: CareState):
        return [
            Send(
                "specialist_worker",
                {
                    "patient_id": state["patient_id"],
                    "care_request": state["care_request"],
                    "acuity": state["acuity"],
                    "specialist": item["specialist"],
                    "objective": item["objective"],
                },
            )
            for item in state["assignments"]
        ]

    # --- Node 3: Parallel Specialist Worker (Level 2 Tool-Calling Agents) ---
    def specialist_worker(state: SpecialistSliceState):
        t0 = time.perf_counter()
        label, agent = SPECIALIST_AGENTS[state["specialist"]]
        # Context isolation: pass only patient_id, acuity, and targeted objective;
        # the specialist retrieves its exact clinical slice via its own tools.
        prompt = (
            f"patient_id={state['patient_id']} | acuity={state['acuity']}\n"
            f"Objective: {state['objective']}\n"
            f"Care Request: {state['care_request']}\n"
            "Call your specialized tools for this patient_id now and return concise bullets."
        )
        result = invoke_with_backoff(
            agent.invoke,
            {"messages": [HumanMessage(content=prompt)]},
        )
        text = result["messages"][-1].content.strip()
        tools_used = _extract_called_tools(result["messages"])
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "specialist_outputs": [
                {
                    "specialist": state["specialist"],
                    "label": label,
                    "objective": state["objective"],
                    "output": text,
                    "tools": tools_used,
                    "elapsed_s": elapsed,
                }
            ],
            "trace": [
                {
                    "stage": "3. Parallel Specialist",
                    "agent": label,
                    "status": "COMPLETED",
                    "elapsed_s": elapsed,
                    "detail": state["objective"],
                    "tools": tools_used,
                }
            ],
        }

    # --- Node 4: Packet Assembler (Synthesis & Targeted Revision) ---
    def packet_assembler(state: CareState):
        t0 = time.perf_counter()
        specialist_notes = "\n\n".join(
            f"### {item['label']}\n{item['output']}"
            for item in state["specialist_outputs"]
        )

        if state["revisions"] == 0:
            prompt = (
                "Synthesize the specialist findings into a crisp, complete **CareBridge Patient Transition Packet** "
                "(450-650 words total; use concise bullet points rather than wide tables so every section fits cleanly) "
                "with these exact four markdown headings:\n"
                "## 1. Clinician & Nurse Handoff Summary\n"
                "## 2. Medication Reconciliation & Safety Actions\n"
                "## 3. Follow-Up Schedule & Support Programs\n"
                "## 4. Patient & Caregiver Action Plan\n\n"
                "In Section 4, use warm plain language, daily self-care steps, and explicit Green/Yellow/Red warning signs. "
                "Preserve every dose, allergy, lab flag, and appointment slot faithfully.\n\n"
                f"Patient Chart:\n{state['patient_snapshot']}\n\n"
                f"Specialist Reports:\n{specialist_notes}"
            )
        else:
            prompt = (
                "Revise the CareBridge Packet (keep 450-650 words total, concise bullets, all 4 headings complete) "
                "to fix EVERY safety or clarity issue noted below:\n\n"
                f"Issues to Fix:\n{state['review_notes']}\n\n"
                f"Patient Chart:\n{state['patient_snapshot']}\n\n"
                f"Specialist Reports:\n{specialist_notes}\n\n"
                f"Previous Draft:\n{state['care_packet']}"
            )

        reply = invoke_with_backoff(assembler_model.invoke, prompt)
        elapsed = round(time.perf_counter() - t0, 2)
        version = state["revisions"] + 1
        return {
            "care_packet": reply.content.strip(),
            "trace": [
                {
                    "stage": "4. Packet Assembler",
                    "agent": "Care Packet Synthesizer",
                    "status": f"DRAFT v{version}",
                    "elapsed_s": elapsed,
                    "detail": "Synthesized 4-section patient & clinician transition packet"
                    if state["revisions"] == 0
                    else f"Revised packet addressing reviewer findings (v{version})",
                    "tools": [],
                }
            ],
        }

    # --- Node 5a & 5b: Parallel Maker-Checker Reviewers ---
    def make_checker(checker_key: str, checker_name: str, rubric: str):
        def checker(state: CareState):
            t0 = time.perf_counter()
            # Keep checker prompt focused on chart + packet + pharmacy findings for safety
            med_findings = next(
                (s["output"] for s in state["specialist_outputs"] if s["specialist"] == "pharmacy"),
                "",
            )
            verdict: CheckerVerdict = invoke_with_backoff(
                checker_llm.invoke,
                f"You are the {checker_name}.\nRubric: {rubric}\n\n"
                f"Patient Chart:\n{state['patient_snapshot']}\n\n"
                + (f"Pharmacist Audit:\n{med_findings}\n\n" if checker_key == "safety" and med_findings else "")
                + f"CareBridge Packet:\n{state['care_packet']}",
            )
            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "review_votes": [
                    {
                        "checker": checker_name,
                        "key": checker_key,
                        "passed": verdict.passed,
                        "severity": verdict.severity,
                        "findings": verdict.findings,
                        "elapsed_s": elapsed,
                    }
                ],
                "trace": [
                    {
                        "stage": "5. Maker-Checker Audit",
                        "agent": checker_name,
                        "status": verdict.severity,
                        "elapsed_s": elapsed,
                        "detail": verdict.findings,
                        "tools": [],
                    }
                ],
            }

        return checker

    safety_checker = make_checker(
        "safety",
        "Clinical Safety & Med-Rec Checker",
        "Verify every critical/high drug interaction, renal dosing alert, abnormal lab, "
        "and documented allergy guardrail from the chart/pharmacist audit is addressed without unsafe meds.",
    )

    clarity_checker = make_checker(
        "clarity",
        "Completeness & Patient Clarity Checker",
        "Verify all 4 sections are present, concrete follow-up appointments and support programs are listed, "
        "and the patient/caregiver plan uses clear plain language with explicit ER warning signs.",
    )

    # --- Node 6: Review Tally (Gatekeeper) ---
    def review_tally(state: CareState):
        latest = state["review_votes"][-2:]
        all_passed = all(v["passed"] for v in latest)
        notes = "; ".join(f"{v['checker']}: {v['findings']}" for v in latest if not v["passed"])
        if not notes:
            notes = "Both safety and clarity checkers passed."
        next_revisions = state["revisions"] if all_passed else state["revisions"] + 1
        return {
            "review_passed": all_passed,
            "review_notes": notes,
            "revisions": next_revisions,
            "trace": [
                {
                    "stage": "6. Safety Gate",
                    "agent": "Maker-Checker Gate",
                    "status": "APPROVED" if all_passed else "REVISION REQUESTED",
                    "elapsed_s": 0.0,
                    "detail": notes,
                    "tools": [],
                }
            ],
        }

    def after_tally(state: CareState):
        if state["review_passed"] or state["revisions"] > MAX_REVISIONS:
            return "done"
        return "revise"

    builder = StateGraph(CareState)
    builder.add_node("intake_router", intake_router)
    builder.add_node("care_orchestrator", care_orchestrator)
    builder.add_node("specialist_worker", specialist_worker)
    builder.add_node("packet_assembler", packet_assembler)
    builder.add_node("safety_checker", safety_checker)
    builder.add_node("clarity_checker", clarity_checker)
    builder.add_node("review_tally", review_tally)

    builder.add_edge(START, "intake_router")
    builder.add_edge("intake_router", "care_orchestrator")
    builder.add_conditional_edges("care_orchestrator", dispatch_specialists, ["specialist_worker"])
    builder.add_edge("specialist_worker", "packet_assembler")
    builder.add_edge("packet_assembler", "safety_checker")
    builder.add_edge("packet_assembler", "clarity_checker")
    builder.add_edge("safety_checker", "review_tally")
    builder.add_edge("clarity_checker", "review_tally")
    builder.add_conditional_edges(
        "review_tally",
        after_tally,
        {"revise": "packet_assembler", "done": END},
    )
    return builder.compile()


def run_carebridge_case(patient_id: str, care_request: str | None = None) -> dict[str, Any]:
    """Execute the full CareBridge multi-agent workflow and collect timing metrics."""
    rec = get_patient_record(patient_id)
    if not rec:
        raise ValueError(f"Unknown patient_id: {patient_id}")

    graph = build_carebridge_graph()
    snapshot = format_patient_snapshot(rec)
    request_text = (care_request or rec["care_request"]).strip()

    t_start = time.perf_counter()
    # Cap concurrent parallel branches to 2 to stay friendly with Groq free-tier TPM
    result = graph.invoke(
        {
            "patient_id": patient_id,
            "patient_snapshot": snapshot,
            "care_request": request_text,
            "acuity": "",
            "intake_rationale": "",
            "focus_priorities": [],
            "assignments": [],
            "specialist_outputs": [],
            "care_packet": "",
            "review_votes": [],
            "review_passed": False,
            "review_notes": "",
            "revisions": 0,
            "trace": [],
        },
        config={"max_concurrency": 2},
    )
    total_wall_s = round(time.perf_counter() - t_start, 2)

    specialist_sum_s = round(
        sum(item.get("elapsed_s", 0.0) for item in result.get("specialist_outputs", [])),
        2,
    )
    specialist_max_s = round(
        max((item.get("elapsed_s", 0.0) for item in result.get("specialist_outputs", [])), default=0.0),
        2,
    )
    parallel_saved_s = round(max(0.0, specialist_sum_s - specialist_max_s), 2)

    return {
        **result,
        "patient": rec,
        "mermaid": graph.get_graph().draw_mermaid(),
        "metrics": {
            "total_wall_s": total_wall_s,
            "specialist_sum_s": specialist_sum_s,
            "specialist_parallel_s": specialist_max_s,
            "parallel_saved_s": parallel_saved_s,
            "specialist_count": len(result.get("specialist_outputs", [])),
            "tools_called": sum(
                len(item.get("tools", [])) for item in result.get("specialist_outputs", [])
            ),
        },
    }
