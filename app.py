"""CareBridge: Healthcare Patient Management Multi-Agent Streamlit App."""

from __future__ import annotations

from copy import deepcopy
import streamlit as st
import streamlit.components.v1 as components

from carebridge.config import GROQ_MODEL, get_groq_api_key
from carebridge.data import (
    PATIENT_RECORDS,
    reset_active_custom_patient,
    set_active_custom_patient,
)
from carebridge.graph import run_carebridge_case

st.set_page_config(
    page_title="CareBridge | Multi-Agent Patient Coordinator",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clinical styling
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.7rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-box p {
        margin: 0.45rem 0 0 0;
        color: #E2E8F0;
        font-size: 0.97rem;
    }
    .pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255,255,255,0.16);
        color: #FFFFFF;
        margin-right: 0.4rem;
        margin-top: 0.55rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_mermaid(mermaid_code: str) -> None:
    """Render LangGraph Mermaid diagram cleanly inside Streamlit."""
    html = f"""
    <div class="mermaid" style="background:#FFFFFF; padding:12px; border-radius:10px; border:1px solid #E2E8F0;">
    {mermaid_code}
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
    </script>
    """
    components.html(html, height=430, scrolling=True)


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-box">
      <h1>CareBridge — Multi-Agent Patient Care & Discharge Coordinator</h1>
      <p>
        Solving complex hospital-to-home care transitions and chronic-care escalations with specialized,
        tool-isolated LangGraph agents running on <strong>Groq ({GROQ_MODEL})</strong>.
      </p>
      <span class="pill">1. Intake Router</span>
      <span class="pill">2. Care Orchestrator</span>
      <span class="pill">3. 4x Parallel Tool Specialists</span>
      <span class="pill">4. Packet Synthesizer</span>
      <span class="pill">5. 2x Parallel Maker-Checker Safety Gate</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: API Status & Patient Selector / Custom Case Editor
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System & Patient Intake")
    has_key = bool(get_groq_api_key())
    if has_key:
        st.success(f"Groq API Key loaded · `{GROQ_MODEL}`")
    else:
        st.error(
            "GROQ_API_KEY not found. Add it to `.streamlit/secrets.toml` or Streamlit Cloud Secrets."
        )

    case_options = {
        f"{pid} · {rec['name']} ({rec['care_setting']})": pid
        for pid, rec in PATIENT_RECORDS.items()
    }
    case_options["CUSTOM · Create / Edit Patient Case"] = "CUSTOM"

    selected_label = st.selectbox("Select Patient Case", list(case_options.keys()))
    selected_id = case_options[selected_label]

    if selected_id == "CUSTOM":
        base_rec = deepcopy(PATIENT_RECORDS["PT-1001"])
        base_rec["patient_id"] = "PT-CUSTOM"
        st.subheader("Custom Patient Chart")
        base_rec["name"] = st.text_input("Patient Name", value="Suresh Menon")
        col_a, col_b = st.columns(2)
        with col_a:
            base_rec["age"] = int(st.number_input("Age", min_value=1, max_value=110, value=64))
        with col_b:
            base_rec["sex"] = st.selectbox("Sex", ["Male", "Female", "Other"])
        base_rec["care_setting"] = st.text_input(
            "Care Setting", value="Inpatient Discharge -> Home"
        )
        diagnoses_txt = st.text_area(
            "Diagnoses (comma-separated)",
            value="Atrial Fibrillation, Chronic Kidney Disease Stage 3, Osteoarthritis",
            height=68,
        )
        allergies_txt = st.text_input("Allergies (comma-separated)", value="Sulfa drugs")
        meds_txt = st.text_area(
            "Active Medications (one per line)",
            value=(
                "Apixaban 5 mg PO twice daily\n"
                "Diclofenac 50 mg PO twice daily\n"
                "Metformin 1000 mg PO twice daily\n"
                "Furosemide 20 mg PO once daily"
            ),
            height=105,
        )
        egfr_val = st.text_input("eGFR", value="38 mL/min/1.73m2")
        k_val = st.text_input("Potassium", value="4.8 mEq/L")
        base_rec["primary_diagnoses"] = [d.strip() for d in diagnoses_txt.split(",") if d.strip()]
        base_rec["allergies"] = [a.strip() for a in allergies_txt.split(",") if a.strip()]
        base_rec["medications"] = [m.strip() for m in meds_txt.splitlines() if m.strip()]
        base_rec["labs"] = {"eGFR": egfr_val, "Potassium": k_val}
        base_rec["insurance_plan"] = st.selectbox(
            "Insurance Plan",
            ["Senior Care Gold", "Metro Health Plus", "Employer Care Standard", "Family Shield Plan"],
        )
        base_rec["care_request"] = (
            "Complete discharge medication safety review, check renal dosing and bleeding risk, "
            "arrange 7-day follow-up & labs, and provide plain-language home care instructions."
        )
        active_rec = base_rec
    else:
        active_rec = deepcopy(PATIENT_RECORDS[selected_id])

    st.divider()
    with st.expander("Override Meds / Allergies (Test Safety Gate)", expanded=False):
        override_meds = st.text_area(
            "Medications (one per line)",
            value="\n".join(active_rec["medications"]),
            height=110,
            key=f"meds_{selected_id}",
        )
        override_allergies = st.text_input(
            "Allergies (comma-separated)",
            value=", ".join(active_rec["allergies"]),
            key=f"allergy_{selected_id}",
        )
        active_rec["medications"] = [m.strip() for m in override_meds.splitlines() if m.strip()]
        active_rec["allergies"] = [a.strip() for a in override_allergies.split(",") if a.strip()]

# ---------------------------------------------------------------------------
# Patient Chart Card + Run Trigger
# ---------------------------------------------------------------------------
chart_col, req_col = st.columns([1.15, 1])

with chart_col:
    st.subheader(f"Patient Chart: {active_rec['name']} ({active_rec['patient_id']})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Age / Sex", f"{active_rec['age']}y · {active_rec['sex']}")
    c2.metric("Setting", active_rec["care_setting"].split("->")[0].strip())
    c3.metric("Active Meds", len(active_rec["medications"]))

    with st.expander("View Vitals, Labs, Allergies & Medications", expanded=True):
        st.markdown(f"**Diagnoses:** {', '.join(active_rec['primary_diagnoses'])}")
        st.markdown(f"**Allergies:** {', '.join(active_rec['allergies'])}")
        st.markdown(
            "**Vitals:** " + " · ".join(f"`{k}: {v}`" for k, v in active_rec["vitals"].items())
        )
        st.markdown(
            "**Labs:** " + " · ".join(f"`{k}: {v}`" for k, v in active_rec["labs"].items())
        )
        st.markdown("**Medications:**")
        for med in active_rec["medications"]:
            st.markdown(f"- {med}")
        st.caption(f"Insurance: {active_rec['insurance_plan']} | Language: {active_rec['preferred_language']}")

with req_col:
    st.subheader("Care Coordination Request")
    care_request = st.text_area(
        "What should the CareBridge multi-agent team coordinate?",
        value=active_rec["care_request"],
        height=170,
        key=f"req_{selected_id}",
    )
    run_clicked = st.button(
        "Run Multi-Agent Care Coordination",
        type="primary",
        use_container_width=True,
        disabled=not has_key,
    )
    st.info(
        "**Why Multi-Agent?** 4 specialist agents run **in parallel** with isolated clinical tools "
        "(Triage, Pharmacy, Scheduling, Patient Education), followed by **2 parallel Maker-Checker "
        "safety reviewers** that catch medication/renal/allergy hazards before release."
    )

# ---------------------------------------------------------------------------
# Execute Multi-Agent Graph
# ---------------------------------------------------------------------------
if run_clicked:
    token = set_active_custom_patient(active_rec)
    try:
        with st.status("Running CareBridge Multi-Agent Team on Groq...", expanded=True) as status:
            st.write("1. Intake Router classifying acuity & clinical priorities...")
            st.write("2. Care Orchestrator fanning out 4 parallel specialist agents...")
            st.write("3. Specialists invoking EHR, pharmacy, scheduling & education tools...")
            st.write("4. Synthesizing Care Packet & running parallel Maker-Checker safety audit...")
            result = run_carebridge_case(active_rec["patient_id"], care_request)
            st.session_state["last_result"] = result
            status.update(
                label=(
                    f"Completed in {result['metrics']['total_wall_s']}s · "
                    f"Safety Gate: {'APPROVED' if result['review_passed'] else 'NEEDS CLINICIAN REVIEW'}"
                ),
                state="complete",
                expanded=False,
            )
    except Exception as exc:
        st.error(f"Workflow failed: {exc}")
    finally:
        reset_active_custom_patient(token)

# ---------------------------------------------------------------------------
# Results Dashboard
# ---------------------------------------------------------------------------
result = st.session_state.get("last_result")
if result:
    st.divider()
    metrics = result["metrics"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Acuity Tier", result["acuity"].replace("_", " ").title())
    m2.metric("Parallel Specialists", metrics["specialist_count"])
    m3.metric("Tools Executed", metrics["tools_called"])
    m4.metric(
        "Parallel Speedup",
        f"{metrics['specialist_parallel_s']}s",
        delta=f"-{metrics['parallel_saved_s']}s vs sequential ({metrics['specialist_sum_s']}s)",
    )
    gate_label = "APPROVED" if result["review_passed"] else "ESCALATED"
    m5.metric("Safety Gate", gate_label, delta=f"{result['revisions']} revision(s)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Patient & Clinician Packet",
            "Parallel Specialist Reports",
            "Maker-Checker Safety Audit",
            "Execution Trace & Metrics",
            "Architecture & Benefits",
        ]
    )

    with tab1:
        st.markdown(f"**Router Rationale:** {result['intake_rationale']}")
        st.markdown(
            "**Top Priorities:** " + " · ".join(f"`{p}`" for p in result["focus_priorities"])
        )
        st.markdown("---")
        st.markdown(result["care_packet"])
        st.download_button(
            "Download Transition Care Packet (.md)",
            data=result["care_packet"],
            file_name=f"CareBridge_{result['patient']['patient_id']}_Packet.md",
            mime="text/markdown",
        )

    with tab2:
        st.caption(
            "Level 2 specialists executed concurrently via LangGraph `Send`, each with isolated context and domain tools."
        )
        outputs = result["specialist_outputs"]
        cols = st.columns(2)
        for idx, item in enumerate(outputs):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"#### {item['label']}")
                    st.caption(
                        f"Latency: `{item['elapsed_s']}s` · Tools called: "
                        + (", ".join(f"`{t}`" for t in item["tools"]) or "`none`")
                    )
                    st.markdown(f"**Objective:** {item['objective']}")
                    st.markdown(item["output"])

    with tab3:
        st.caption(
            "Two independent reviewers audit every assembled packet in parallel. Any failure triggers a targeted revision."
        )
        for idx, vote in enumerate(result["review_votes"], start=1):
            badge = "PASS" if vote["passed"] else vote["severity"]
            icon = "✅" if vote["passed"] else "⚠️"
            with st.container(border=True):
                st.markdown(f"**{icon} Check #{idx}: {vote['checker']}** — `{badge}` ({vote['elapsed_s']}s)")
                st.write(vote["findings"])

    with tab4:
        st.subheader("End-to-End Agent Execution Trace")
        trace_rows = []
        for step in result["trace"]:
            trace_rows.append(
                {
                    "Stage": step["stage"],
                    "Agent": step["agent"],
                    "Status": step["status"],
                    "Latency (s)": step["elapsed_s"],
                    "Tools Called": ", ".join(step["tools"]) if step["tools"] else "—",
                    "Detail": step["detail"],
                }
            )
        st.dataframe(trace_rows, use_container_width=True, hide_index=True)

        st.markdown(
            f"- **Total End-to-End Wall Time:** `{metrics['total_wall_s']}s`\n"
            f"- **Sum of Individual Specialist Times (if sequential):** `{metrics['specialist_sum_s']}s`\n"
            f"- **Actual Parallel Specialist Stage Time:** `{metrics['specialist_parallel_s']}s`\n"
            f"- **Time Saved via Parallel Fan-Out:** `{metrics['parallel_saved_s']}s`"
        )

    with tab5:
        st.subheader("Multi-Agent Graph Topology & Design Benefits")
        col_arch, col_ben = st.columns([1.25, 1])
        with col_arch:
            _render_mermaid(result["mermaid"])
        with col_ben:
            st.markdown(
                """
                **Patterns Combined:**
                1. **Router / Decision Step** (`intake_router`): Classifies acuity (`routine_outpatient`, `complex_discharge`, `urgent_escalation`) using strict JSON Schema decoding.
                2. **Orchestrator + Parallel Workers** (`care_orchestrator` -> `Send`): Fans out up to 4 independent specialist agents concurrently.
                3. **Tool & Context Isolation** (Level 2 `create_agent` specialists): Each specialist receives only its assigned objective and domain tools (vitals/LACE risk, drug-interaction/renal audit, scheduling/insurance, or patient education).
                4. **Maker-Checker Reflection Loop** (`safety_checker` + `clarity_checker` -> `review_tally`): Parallel clinical-safety and patient-clarity auditors verify the packet before release and trigger targeted rewrites if any alert is missed.
                """
            )
