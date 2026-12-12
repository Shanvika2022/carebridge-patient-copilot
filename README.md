# CareBridge — Healthcare Patient Management Multi-Agent System

CareBridge is a Streamlit + LangGraph multi-agent application powered by **Groq (`openai/gpt-oss-120b`)** for **Healthcare Patient Management** (hospital-to-home discharge coordination and high-risk outpatient care transitions).

## Why This Problem Needs a Multi-Agent Architecture

Coordinating a complex patient discharge or chronic-care escalation requires simultaneously auditing vitals/readmission risk, reconciling medications against allergies and renal labs, booking within-SLA specialist follow-ups, and translating medical instructions into plain language for patients and caregivers.

CareBridge solves this using four complementary patterns:
1. **Intake Router (`intake_router`)**: Classifies acuity (`routine_outpatient`, `complex_discharge`, `urgent_escalation`) and top clinical priorities via Groq `json_schema` (`strict=True`) structured output.
2. **Care Orchestrator + Parallel Workers (`care_orchestrator` -> LangGraph `Send`)**: Splits the case across up to four specialist workstreams running **in parallel** to reduce end-to-end latency.
3. **Level-2 Tool-Isolated Specialists (`create_agent`)**:
   - **Clinical Triage & Risk Specialist**: `lookup_patient_vitals_labs`, `calculate_readmission_risk`
   - **Clinical Pharmacist (Med-Rec)**: `check_drug_interactions`, `check_renal_dosing_and_allergies`
   - **Care Scheduling & Resource Navigator**: `find_clinic_slots`, `check_insurance_and_support_programs`
   - **Patient Education & Adherence Coach**: `get_patient_language_and_literacy_profile`, `get_condition_education_sheet`
4. **Parallel Maker-Checker Safety Gate (`safety_checker` + `clarity_checker` -> `review_tally`)**: Independently verifies medication/renal/allergy safety and plain-language completeness before releasing the Care Packet, looping back for targeted revisions if a gap is found.

> **Disclaimer:** CareBridge uses synthetic patient charts and rule tables for educational/demonstration purposes and is not a substitute for licensed clinical judgment.

## Local Setup & Running

1. Ensure `.streamlit/secrets.toml` contains your Groq key (never commit this file):
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
2. Install dependencies and run Streamlit:
   ```bash
   uv venv
   uv pip install -r requirements.txt
   uv run streamlit run app.py
   ```

## Pushing to GitHub & Deploying on Streamlit Cloud

1. Verify secrets are ignored by Git (`.gitignore` excludes `.streamlit/secrets.toml` and `.env`).
2. Push to GitHub:
   ```bash
   git status
   git push -u origin main
   ```
3. Deploy on [share.streamlit.io](https://share.streamlit.io/):
   - Click **New app** -> pick your GitHub repo, branch `main`, and main file path `app.py`.
   - Open **Advanced settings -> Secrets** and paste:
     ```toml
     GROQ_API_KEY = "your_groq_api_key"
     ```
   - Click **Deploy**.
