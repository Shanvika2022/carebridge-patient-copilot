"""Domain-specialized tools for CareBridge patient management specialists."""

from __future__ import annotations

from langchain_core.tools import tool

from carebridge.data import (
    CLINIC_SLOTS,
    DRUG_INTERACTION_RULES,
    EDUCATION_SHEETS,
    SUPPORT_PROGRAMS,
    get_patient_record,
)


def _format_dict(data: dict) -> str:
    return "; ".join(f"{k}: {v}" for k, v in data.items())


# ---------------------------------------------------------------------------
# 1. Triage & Risk Specialist Tools
# ---------------------------------------------------------------------------
@tool
def lookup_patient_vitals_labs(patient_id: str) -> str:
    """Retrieve a patient's diagnoses, vitals, lab results, and care setting."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."
    return (
        f"Patient: {rec['name']} ({rec['age']}y {rec['sex']}), Setting: {rec['care_setting']}\n"
        f"Diagnoses: {', '.join(rec['primary_diagnoses'])}\n"
        f"Vitals: {_format_dict(rec['vitals'])}\n"
        f"Labs: {_format_dict(rec['labs'])}"
    )


@tool
def calculate_readmission_risk(patient_id: str) -> str:
    """Compute a LACE-style readmission/escalation risk score and key risk drivers."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."

    util = rec.get("utilization", {})
    los = int(util.get("length_of_stay_days", 0))
    ed_visits = int(util.get("ed_visits_last_6_months", 0))
    comorbidities = int(util.get("charlson_comorbidity_count", 1))
    lives_alone = bool(util.get("lives_alone", False))

    # Simplified LACE-inspired scoring (0-19+)
    l_score = min(los, 5) if los <= 4 else (5 if los <= 6 else 7)
    a_score = 3 if "discharge" in rec["care_setting"].lower() or "ed" in rec["care_setting"].lower() else 0
    c_score = min(comorbidities, 5)
    e_score = min(ed_visits, 4)
    total = l_score + a_score + c_score + e_score

    drivers = []
    if los >= 3:
        drivers.append(f"inpatient stay {los} days")
    if ed_visits >= 1:
        drivers.append(f"{ed_visits} ED visit(s) in past 6 months")
    if comorbidities >= 3:
        drivers.append(f"{comorbidities} chronic comorbidities")
    if lives_alone:
        drivers.append("lives alone (social/fall support needed)")
        total += 1

    tier = "HIGH" if total >= 10 else ("MODERATE" if total >= 6 else "LOW")
    return (
        f"Readmission/Escalation Risk Score: {total} ({tier} RISK). "
        f"Drivers: {', '.join(drivers) if drivers else 'stable outpatient baseline'}."
    )


# ---------------------------------------------------------------------------
# 2. Clinical Pharmacist (Medication Reconciliation) Tools
# ---------------------------------------------------------------------------
@tool
def check_drug_interactions(patient_id: str) -> str:
    """Scan the patient's active medication list for known drug-drug interactions."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."

    meds = rec.get("medications", [])
    meds_lower = " | ".join(meds).lower()
    hits = []
    for rule in DRUG_INTERACTION_RULES:
        a, b = rule["pair"]
        if a in meds_lower and b in meds_lower:
            hits.append(f"[{rule['severity']}] {a.title()} + {b.title()}: {rule['detail']}")

    if not hits:
        return (
            "Medications reviewed: "
            + "; ".join(meds)
            + "\nNo major pairwise interactions triggered in rule database."
        )
    return "Medications reviewed: " + "; ".join(meds) + "\nFindings:\n- " + "\n- ".join(hits)


@tool
def check_renal_dosing_and_allergies(patient_id: str) -> str:
    """Cross-check active medications against patient allergies and renal/lab thresholds."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."

    meds_lower = " | ".join(rec.get("medications", [])).lower()
    allergies = rec.get("allergies", [])
    allergies_lower = " | ".join(allergies).lower()
    labs = rec.get("labs", {})

    alerts = []

    # Parse numeric eGFR and Potassium if present
    egfr_val = None
    egfr_raw = str(labs.get("eGFR", ""))
    for token in egfr_raw.replace("/", " ").split():
        if token.isdigit():
            egfr_val = int(token)
            break

    k_val = None
    k_raw = str(labs.get("Potassium", ""))
    for token in k_raw.split():
        try:
            k_val = float(token)
            break
        except ValueError:
            continue

    if egfr_val is not None:
        if "metformin" in meds_lower and egfr_val < 45:
            alerts.append(
                f"RENAL ALERT: eGFR is {egfr_val} mL/min (<45). Metformin 1000 mg twice daily "
                f"(2000 mg/day) exceeds recommended renal cap (max 1000 mg/day for eGFR 30-44; avoid if <30)."
            )
        if ("ibuprofen" in meds_lower or "diclofenac" in meds_lower) and egfr_val < 60:
            alerts.append(
                f"RENAL/GI ALERT: Systemic NSAID present with eGFR {egfr_val}. High risk of AKI; discontinue NSAID."
            )
        if "spironolactone" in meds_lower and egfr_val < 45:
            alerts.append(
                f"MONITORING ALERT: Spironolactone with eGFR {egfr_val} requires close BMP/K+ monitoring within 5-7 days."
            )

    if k_val is not None and k_val >= 4.8:
        if "spironolactone" in meds_lower or "sacubitril/valsartan" in meds_lower:
            alerts.append(
                f"POTASSIUM ALERT: K+ is {k_val} mEq/L (upper limit) while on RAAS/MRA therapy; order Day +5 BMP and avoid NSAIDs/salt substitutes."
            )

    if "sulfa" in allergies_lower and "furosemide" in meds_lower:
        alerts.append(
            "ALLERGY NOTE: Documented Sulfa allergy with Furosemide (loop diuretic). "
            "Sulfonamide antibiotic cross-reactivity is generally low, but monitor for rash/hives and verify tolerance."
        )
    if ("penicillin" in allergies_lower or "amoxicillin" in allergies_lower):
        alerts.append(
            f"ALLERGY GUARDRAIL: Documented beta-lactam allergy ({', '.join(allergies)}). Avoid Penicillins/Amoxicillin."
        )
    if "peanut" in allergies_lower:
        alerts.append("ALLERGY GUARDRAIL: Severe peanut anaphylaxis — confirm EpiPen availability and school allergy plan.")

    if not alerts:
        return f"Allergies: {', '.join(allergies)}. Labs: {_format_dict(labs)}. No renal/allergy contraindications flagged."
    return (
        f"Allergies: {', '.join(allergies)}\n"
        f"Renal/Lab Flags:\n- " + "\n- ".join(alerts)
    )


# ---------------------------------------------------------------------------
# 3. Care Scheduling & Resource Navigator Tools
# ---------------------------------------------------------------------------
@tool
def find_clinic_slots(specialty: str) -> str:
    """Look up available follow-up slots for a clinical specialty, lab, physiotherapy, or primary care."""
    query = specialty.lower().strip()
    matched = []
    for key, slots in CLINIC_SLOTS.items():
        if key in query or query in key:
            matched.append(f"{key.title()}: " + " | ".join(slots))
    if not matched:
        return (
            f"No direct match for '{specialty}'. Available calendars: "
            + ", ".join(CLINIC_SLOTS.keys())
        )
    return "\n".join(matched)


@tool
def check_insurance_and_support_programs(patient_id: str) -> str:
    """Check covered transition programs (RPM, home health, PT, transport, coaching) for the patient's plan."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."
    plan = rec.get("insurance_plan", "")
    for plan_name, details in SUPPORT_PROGRAMS.items():
        if plan_name.lower() in plan.lower():
            return f"Insurance: {plan}\n{details}"
    return f"Insurance: {plan}\nStandard transition nurse check-in covered; confirm specialty copays."


# ---------------------------------------------------------------------------
# 4. Patient Communication & Education Tools
# ---------------------------------------------------------------------------
@tool
def get_patient_language_and_literacy_profile(patient_id: str) -> str:
    """Get preferred language, living situation, and caregiver communication context."""
    rec = get_patient_record(patient_id)
    if not rec:
        return f"No record found for patient_id={patient_id}."
    lives_alone = rec.get("utilization", {}).get("lives_alone", False)
    return (
        f"Patient: {rec['name']} ({rec['age']}y)\n"
        f"Preferred communication: {rec.get('preferred_language', 'Plain English')}\n"
        f"Living situation: {'Lives alone (emphasize safety & support contacts)' if lives_alone else 'Lives with family/caregiver'}"
    )


@tool
def get_condition_education_sheet(topic: str) -> str:
    """Fetch condition-specific daily self-care and red-flag instructions.
    Topics: heart_failure, kidney, post_op_knee, diabetes, asthma."""
    query = topic.lower().strip()
    found = []
    for key, sheet in EDUCATION_SHEETS.items():
        if key in query or any(word in key for word in query.split()):
            found.append(f"[{key}] {sheet}")
    if not found:
        return "Available sheets: " + ", ".join(EDUCATION_SHEETS.keys())
    return "\n".join(found)
