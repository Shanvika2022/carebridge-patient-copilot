"""Synthetic patient charts, clinical rules, scheduling slots, and education data."""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from typing import Any

PATIENT_RECORDS: dict[str, dict[str, Any]] = {
    "PT-1001": {
        "patient_id": "PT-1001",
        "name": "Ramesh Kulkarni",
        "age": 68,
        "sex": "Male",
        "preferred_language": "English (simple terms; lives with daughter)",
        "care_setting": "Inpatient Discharge -> Home",
        "primary_diagnoses": [
            "Acute Decompensated Heart Failure (HFrEF, EF 32%)",
            "Chronic Kidney Disease Stage 3b",
            "Type 2 Diabetes Mellitus",
        ],
        "allergies": ["Penicillin (rash)", "Sulfa drugs (hives)"],
        "vitals": {
            "BP": "118/74 mmHg",
            "HR": "76 bpm",
            "SpO2": "95% on room air",
            "Weight": "74.2 kg (down 3.4 kg from admission)",
            "Temp": "36.7 C",
        },
        "labs": {
            "eGFR": "36 mL/min/1.73m2",
            "Creatinine": "1.9 mg/dL",
            "Potassium": "4.9 mEq/L",
            "BNP": "640 pg/mL (down from 1450)",
            "HbA1c": "7.9%",
        },
        "medications": [
            "Furosemide 40 mg PO once daily (discharge diuretic)",
            "Sacubitril/Valsartan 24/26 mg PO twice daily",
            "Carvedilol 6.25 mg PO twice daily",
            "Spironolactone 25 mg PO once daily",
            "Metformin 1000 mg PO twice daily",
            "Ibuprofen 400 mg PRN knee pain (patient self-medicating at home)",
        ],
        "utilization": {
            "length_of_stay_days": 5,
            "ed_visits_last_6_months": 2,
            "charlson_comorbidity_count": 4,
            "lives_alone": False,
        },
        "insurance_plan": "Senior Care Gold (covers RPM scale, home nurse 2 visits, generic meds)",
        "care_request": (
            "Prepare safe hospital-to-home discharge transition plan. Check renal dosing and "
            "potassium/NSAID risks, schedule 7-day Cardiology + lab follow-up, enroll in remote "
            "weight monitoring if eligible, and generate plain-language caregiver instructions."
        ),
    },
    "PT-1002": {
        "patient_id": "PT-1002",
        "name": "Meera Nair",
        "age": 72,
        "sex": "Female",
        "preferred_language": "English (large-print friendly; mild hearing loss)",
        "care_setting": "Post-Op Orthopedic Ward -> Home",
        "primary_diagnoses": [
            "Status-post Right Total Knee Replacement (Day 2)",
            "Atrial Fibrillation (on chronic anticoagulation)",
            "GERD",
        ],
        "allergies": ["Codeine (severe nausea/vomiting)"],
        "vitals": {
            "BP": "132/80 mmHg",
            "HR": "82 bpm (irregularly irregular)",
            "SpO2": "97% on room air",
            "Weight": "63.0 kg",
            "Temp": "37.0 C",
        },
        "labs": {
            "eGFR": "58 mL/min/1.73m2",
            "Creatinine": "1.0 mg/dL",
            "Hemoglobin": "10.8 g/dL",
            "Platelets": "215,000 /uL",
        },
        "medications": [
            "Apixaban 5 mg PO twice daily (resumed post-op)",
            "Aspirin 81 mg PO once daily",
            "Acetaminophen 650 mg PO q6h PRN pain",
            "Diclofenac 50 mg PO twice daily (ordered for post-op swelling)",
            "Omeprazole 20 mg PO once daily",
        ],
        "utilization": {
            "length_of_stay_days": 3,
            "ed_visits_last_6_months": 0,
            "charlson_comorbidity_count": 2,
            "lives_alone": True,
        },
        "insurance_plan": "Metro Health Plus (covers 6 home physiotherapy sessions + transport)",
        "care_request": (
            "Coordinate post-op knee replacement discharge home for patient living alone. "
            "Audit bleeding risk across anticoagulants/NSAIDs, arrange home physiotherapy and "
            "orthopedic suture check within 10-14 days, and provide fall-prevention guidance."
        ),
    },
    "PT-1003": {
        "patient_id": "PT-1003",
        "name": "Arjun Verma",
        "age": 54,
        "sex": "Male",
        "preferred_language": "English / Hindi bilingual summary helpful",
        "care_setting": "Outpatient Chronic Care Clinic",
        "primary_diagnoses": [
            "Uncontrolled Type 2 Diabetes Mellitus",
            "Hypertension",
            "Diabetic Peripheral Neuropathy",
        ],
        "allergies": ["No known drug allergies (NKDA)"],
        "vitals": {
            "BP": "148/92 mmHg",
            "HR": "78 bpm",
            "SpO2": "98% on room air",
            "Weight": "91.5 kg",
            "Temp": "36.6 C",
        },
        "labs": {
            "eGFR": "68 mL/min/1.73m2",
            "Creatinine": "1.1 mg/dL",
            "HbA1c": "9.8% (up from 8.4%)",
            "Urine_ACR": "145 mg/g (microalbuminuria)",
            "LDL": "138 mg/dL",
        },
        "medications": [
            "Metformin ER 1000 mg PO once daily",
            "Glimepiride 2 mg PO once daily",
            "Amlodipine 5 mg PO once daily",
            "Atorvastatin 20 mg PO at bedtime",
        ],
        "utilization": {
            "length_of_stay_days": 0,
            "ed_visits_last_6_months": 1,
            "charlson_comorbidity_count": 2,
            "lives_alone": False,
        },
        "insurance_plan": "Employer Care Standard (covers Diabetes Educator + tele-nutrition)",
        "care_request": (
            "Outpatient care-escalation review: HbA1c rose to 9.8% with albuminuria and BP 148/92. "
            "Review medication optimization opportunities, schedule Endocrinology + Diabetes "
            "Educator + retinal screening, and build a practical adherence & diet action plan."
        ),
    },
    "PT-1004": {
        "patient_id": "PT-1004",
        "name": "Ananya Iyer",
        "age": 11,
        "sex": "Female",
        "preferred_language": "English (instructions addressed to parents)",
        "care_setting": "ED Observation -> Home Triage Follow-up",
        "primary_diagnoses": [
            "Moderate Persistent Asthma (recent viral-triggered exacerbation)",
            "Allergic Rhinitis",
        ],
        "allergies": ["Amoxicillin (urticaria)", "Peanut (anaphylaxis - carries EpiPen)"],
        "vitals": {
            "BP": "104/66 mmHg",
            "HR": "102 bpm",
            "SpO2": "94% on room air (post-nebulizer)",
            "Weight": "36.0 kg",
            "Temp": "37.4 C",
        },
        "labs": {
            "Peak_Expiratory_Flow": "72% of personal best (yellow zone)",
            "WBC": "9.4 x10^9/L",
        },
        "medications": [
            "Albuterol HFA 90 mcg 2 puffs q4-6h PRN wheezing (with spacer)",
            "Budesonide/Formoterol 80/4.5 mcg 1 puff twice daily",
            "Prednisolone 30 mg PO once daily x 4 remaining days",
            "Cetirizine 10 mg PO once daily",
        ],
        "utilization": {
            "length_of_stay_days": 1,
            "ed_visits_last_6_months": 2,
            "charlson_comorbidity_count": 1,
            "lives_alone": False,
        },
        "insurance_plan": "Family Shield Plan (covers spacer refill, pediatric pulmonology, school action form)",
        "care_request": (
            "Post-ED pediatric asthma transition: verify safe oral steroid + controller plan, "
            "ensure peanut/amoxicillin safety notes, book 48-72h pediatrician/pulmonology check, "
            "and create a Green/Yellow/Red Asthma Action Plan for parents and school."
        ),
    },
}

DRUG_INTERACTION_RULES: list[dict[str, str]] = [
    {
        "pair": ("sacubitril/valsartan", "spironolactone"),
        "severity": "MODERATE-HIGH",
        "detail": "Additive hyperkalemia & hypotension risk; check serum K+ and renal function within 5-7 days.",
    },
    {
        "pair": ("spironolactone", "ibuprofen"),
        "severity": "HIGH",
        "detail": "NSAIDs blunt diuretic efficacy, worsen renal perfusion (triple-whammy with RAAS blockade), and raise hyperkalemia risk.",
    },
    {
        "pair": ("sacubitril/valsartan", "ibuprofen"),
        "severity": "HIGH",
        "detail": "RAAS inhibitor + NSAID (especially with Furosemide) causes acute kidney injury risk ('triple whammy'). Discontinue Ibuprofen.",
    },
    {
        "pair": ("furosemide", "ibuprofen"),
        "severity": "HIGH",
        "detail": "NSAIDs reduce Furosemide diuresis and precipitate fluid retention / heart failure decompensation.",
    },
    {
        "pair": ("apixaban", "diclofenac"),
        "severity": "CRITICAL",
        "detail": "Oral anticoagulant + systemic NSAID (Diclofenac) markedly increases GI and surgical-site bleeding risk. Recommend stopping Diclofenac.",
    },
    {
        "pair": ("apixaban", "aspirin"),
        "severity": "HIGH",
        "detail": "Dual antithrombotic therapy (Apixaban + Aspirin) increases bleeding risk; confirm with Cardiology/Ortho whether Aspirin 81 mg should be held.",
    },
    {
        "pair": ("aspirin", "diclofenac"),
        "severity": "HIGH",
        "detail": "Combined NSAID + antiplatelet increases GI bleed risk and Diclofenac can interfere with Aspirin cardioprotection.",
    },
    {
        "pair": ("metformin", "glimepiride"),
        "severity": "LOW-MODERATE",
        "detail": "Additive hypoglycemia risk if meals are skipped; educate patient on hypoglycemia symptoms and glucose monitoring.",
    },
    {
        "pair": ("albuterol", "budesonide/formoterol"),
        "severity": "INFO",
        "detail": "Ensure patient understands rescue (Albuterol) vs maintenance (Budesonide/Formoterol) inhaler roles and spacer use.",
    },
]

CLINIC_SLOTS: dict[str, list[str]] = {
    "cardiology": [
        "Dr. S. Mehta (Heart Failure Clinic) - Day +4 at 10:30 AM (In-person + BMP lab draw)",
        "Dr. R. Subramanian (Cardiology) - Day +6 at 2:15 PM (In-person)",
    ],
    "nephrology": [
        "Dr. K. Deshmukh (Renal Clinic) - Day +10 at 11:00 AM",
    ],
    "orthopedics": [
        "Dr. V. Malhotra (Joint Replacement Post-Op) - Day +11 at 9:30 AM (Suture/staple check)",
    ],
    "physiotherapy": [
        "Home Rehab PT Team (Sarah Thomas, PT) - Starts Day +2, Mon/Wed/Fri mornings",
    ],
    "endocrinology": [
        "Dr. P. Krishnan (Diabetes & Metabolism) - Day +7 at 11:15 AM",
        "Certified Diabetes Educator (Telehealth) - Day +3 at 4:00 PM",
    ],
    "ophthalmology": [
        "Diabetic Retinal Screening Clinic - Day +14 at 3:00 PM",
    ],
    "pediatrics": [
        "Dr. N. Banerjee (Pediatric Urgent Follow-up) - Within 48 hours at 10:00 AM",
        "Pediatric Pulmonology (Dr. A. George) - Day +7 at 2:00 PM",
    ],
    "primary_care": [
        "Dr. L. Fernandez (Primary Care Transition Clinic) - Day +5 at 9:00 AM",
        "Telehealth Nurse Navigator Check-in - Within 48 hours at 11:30 AM",
    ],
    "lab": [
        "Outpatient Lab Draw (BMP / K+ / Creatinine) - Day +5 at 8:00 AM",
    ],
}

SUPPORT_PROGRAMS: dict[str, str] = {
    "Senior Care Gold": (
        "Eligible for: (1) Cellular Bluetooth weight scale + BP cuff Remote Patient Monitoring (RPM), "
        "(2) 2 post-discharge Home Health Nurse visits in Week 1, (3) Zero-copay generic formulary meds."
    ),
    "Metro Health Plus": (
        "Eligible for: (1) 6 in-home Physiotherapy sessions pre-authorized, "
        "(2) Curbed medical transport vouchers for post-op Ortho visit, (3) Home safety / grab-bar kit."
    ),
    "Employer Care Standard": (
        "Eligible for: (1) 4 Tele-Nutrition & Diabetes Educator coaching calls, "
        "(2) Glucometer & test-strip discount coverage, (3) Medication adherence SMS reminders."
    ),
    "Family Shield Plan": (
        "Eligible for: (1) Zero-copay AeroChamber spacer replacement, "
        "(2) Pediatric Pulmonology fast-track referral, (3) School Asthma & Allergy Action Plan certification."
    ),
}

EDUCATION_SHEETS: dict[str, str] = {
    "heart_failure": (
        "Daily weights every morning after urinating and before breakfast. Call clinic if weight jumps "
        ">1 kg (2 lbs) in 1 day or >2.3 kg (5 lbs) in 1 week, worsening leg swelling, or shortness of breath "
        "lying flat. Limit sodium <1,500-2,000 mg/day; avoid over-the-counter NSAIDs (ibuprofen/naproxen)."
    ),
    "kidney": (
        "Protect kidneys: avoid NSAID painkillers (ibuprofen, diclofenac, naproxen) and herbal supplements. "
        "Complete Day +5 potassium and creatinine blood test on schedule."
    ),
    "post_op_knee": (
        "Keep surgical dressing clean and dry; watch for redness, warmth, pus, fever >38 C, or calf swelling/pain. "
        "Use walker/cane at all times, remove loose rugs, and take prescribed anticoagulation on exact schedule."
    ),
    "diabetes": (
        "Check fasting and pre-dinner blood glucose; treat blood sugar <70 mg/dL with 15 g fast carbs (rule of 15). "
        "Inspect feet daily for blisters/cuts; attend retinal screening."
    ),
    "asthma": (
        "Green Zone (>=80% peak flow): daily controller inhaler as prescribed. Yellow Zone (50-79%): use rescue "
        "albuterol via spacer and call pediatrician if not improving. Red Zone (<50%, trouble speaking, retractions, "
        "blue lips): give rescue inhaler and seek emergency care immediately."
    ),
}

_ACTIVE_CUSTOM_PATIENT: ContextVar[dict[str, Any] | None] = ContextVar(
    "active_custom_patient", default=None
)


def set_active_custom_patient(record: dict[str, Any] | None):
    """Store a temporary per-run patient override in context-local state."""
    return _ACTIVE_CUSTOM_PATIENT.set(deepcopy(record) if record else None)


def reset_active_custom_patient(token) -> None:
    """Restore previous context-local patient override."""
    _ACTIVE_CUSTOM_PATIENT.reset(token)


def get_patient_record(patient_id: str) -> dict[str, Any] | None:
    """Return active custom patient override (if matching) or synthetic EHR record."""
    custom = _ACTIVE_CUSTOM_PATIENT.get()
    if custom and custom.get("patient_id") == patient_id:
        return custom
    return PATIENT_RECORDS.get(patient_id)
