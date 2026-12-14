"""A plain form for entering a new claim, so reviewers never have to write JSON.
The form builds the same claim schema the pipeline uses and checks inputs with friendly messages.
(In production these fields would be pre-filled by OCR + LLM extraction from the uploaded PDFs.)"""
from datetime import date, timedelta

import streamlit as st

from uw_rag.rules import BASE_DOCS, CONDITION_DOCS

DIAGNOSES = [  # (ICD-10, description, usual procedure)
    ("K35.80", "Acute appendicitis", "Laparoscopic appendectomy"),
    ("I21.4", "NSTEMI myocardial infarction", "PTCA with drug-eluting stent"),
    ("K80.20", "Gallstones without obstruction", "Laparoscopic cholecystectomy"),
    ("M17.11", "Primary osteoarthritis, right knee", "Total knee replacement"),
    ("H25.11", "Age-related nuclear cataract, right eye", "Phacoemulsification with IOL"),
    ("J18.9", "Pneumonia, unspecified organism", "Inpatient IV antibiotic therapy"),
    ("A90", "Dengue fever", "Inpatient supportive care with platelet monitoring"),
    ("S72.001A", "Fracture of neck of right femur", "Hip hemiarthroplasty"),
    ("E11.65", "Type 2 diabetes with hyperglycaemia", "Inpatient glycaemic stabilisation"),
    ("N20.0", "Kidney stone", "Ureteroscopic lithotripsy (URSL)"),
    ("O80", "Normal delivery", "Vaginal delivery"),
    ("C50.911", "Malignant neoplasm of right breast", "Chemotherapy cycle (day care)"),
    ("Z41.1", "Cosmetic surgery encounter", "Rhinoplasty (cosmetic)"),
    ("R10.4", "Abdominal pain, unspecified", "Admission for investigations"),
]
PLANS = {"Basic (Rs 3 lakh)": ("Basic", 300000), "Classic (Rs 5 lakh)": ("Classic", 500000),
         "Premier (Rs 10 lakh)": ("Premier", 1000000), "Elite (Rs 25 lakh)": ("Elite", 2500000)}


def _label(doc: str) -> str:
    return doc.replace("_", " ").capitalize()


def claim_entry_form() -> dict | None:
    """Render the form. Returns a valid claim dict once submitted without errors, else None."""
    dx = st.selectbox("Diagnosis", DIAGNOSES, format_func=lambda d: f"{d[1]}  ({d[0]})")
    claim_type = st.radio("Claim type", ["cashless", "reimbursement"], horizontal=True)
    # Documents depend on diagnosis and claim type, so they sit outside the form and update live.
    needed = BASE_DOCS + CONDITION_DOCS.get(dx[0][:3], []) + ["preauthorisation_approval"]
    with st.form("new_claim"):
        st.markdown("**Treatment**")
        procedure = st.text_input("Procedure", value=dx[2])
        c1, c2, c3 = st.columns(3)
        admit = c1.date_input("Admitted on", value=date.today() - timedelta(days=12))
        discharge = c2.date_input("Discharged on", value=date.today() - timedelta(days=9))
        submitted = c3.date_input("Claim submitted on", value=date.today())
        notes = st.text_area("Clinical notes (from discharge summary)", "As per discharge summary.", height=68)

        st.markdown("**Policy and member**")
        c1, c2, c3 = st.columns(3)
        plan_label = c1.selectbox("Plan", list(PLANS), index=1)
        p_start = c2.date_input("Policy start (first inception)", value=date.today() - timedelta(days=4 * 365))
        p_end = c3.date_input("Policy end (current term)", value=date.today() + timedelta(days=200))
        c1, c2, c3 = st.columns(3)
        prior = c1.number_input("Claims already paid this policy year (Rs)", min_value=0, step=1000)
        declared = c2.multiselect("Conditions declared in proposal", ["hypertension", "diabetes", "hypothyroidism",
                                                                      "asthma", "heart disease"])
        age = c3.number_input("Member age", min_value=0, max_value=100, value=45)
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", ["F", "M"])
        city = c2.text_input("City", "Pune")
        hospital = c3.text_input("Hospital name", "City Care Hospital")
        network = st.checkbox("Network hospital", value=True)

        st.markdown("**Bill (Rs)**")
        c1, c2 = st.columns(2)
        room_rate = c1.number_input("Room rent per day", min_value=0, value=4000, step=500)
        proc_amt = c2.number_input("Procedure / surgery charges", min_value=0, value=60000, step=1000)
        c1, c2 = st.columns(2)
        pharm = c1.number_input("Pharmacy & consumables", min_value=0, value=20000, step=1000)
        inv = c2.number_input("Investigations", min_value=0, value=10000, step=1000)
        c1, c2 = st.columns(2)
        other_desc = c1.text_input("Other item (optional)", placeholder="e.g. toiletries, attendant food")
        other_amt = c2.number_input("Other item amount", min_value=0, step=100)

        st.markdown("**Documents received** (untick anything that is missing)")
        cols = st.columns(2)
        got = [d for i, d in enumerate(needed) if cols[i % 2].checkbox(_label(d), value=True, key=f"doc_{d}")]
        ok = st.form_submit_button("Use this claim", type="primary")

    if not ok:
        return None
    errors = []
    if discharge < admit:
        errors.append("Discharge date is before the admission date.")
    if submitted < discharge:
        errors.append("Claim submission date is before the discharge date.")
    if p_end <= p_start:
        errors.append("Policy end date must be after the policy start date.")
    if proc_amt + pharm + inv + room_rate == 0:
        errors.append("Enter at least one bill amount.")
    if other_amt and not other_desc.strip():
        errors.append("Describe the 'Other item' you entered an amount for.")
    if errors:
        for e in errors:
            st.error("Please check: " + e)
        return None

    stay = max((discharge - admit).days, 1)
    items = [{"item": "Room rent", "category": "room", "amount": float(room_rate * stay)},
             {"item": procedure, "category": "procedure", "amount": float(proc_amt)},
             {"item": "Pharmacy & consumables", "category": "pharmacy", "amount": float(pharm)},
             {"item": "Investigations", "category": "diagnostics", "amount": float(inv)}]
    if other_amt:
        items.append({"item": other_desc.strip(), "category": "other", "amount": float(other_amt)})
    plan, si = PLANS[plan_label]
    amount = sum(i["amount"] for i in items)
    required = BASE_DOCS + CONDITION_DOCS.get(dx[0][:3], [])
    if claim_type == "cashless" or amount > 150000:
        required = required + ["preauthorisation_approval"]
    return {
        "claim_id": "CLM-NEW-" + date.today().strftime("%m%d"),
        "policy": {"policy_id": "HP-NEW", "plan": plan, "sum_insured": si, "policy_start": str(p_start),
                   "policy_end": str(p_end), "prior_claims_paid_this_year": float(prior),
                   "declared_conditions": declared or ["none"]},
        "member": {"age": int(age), "gender": gender, "city": city},
        "provider": {"name": hospital, "network": network},
        "claim_type": claim_type,
        "admission_date": str(admit), "discharge_date": str(discharge), "submission_date": str(submitted),
        "diagnosis": {"icd10": dx[0], "description": dx[1]}, "procedure": procedure,
        "clinical_notes": notes, "room_rent_per_day": float(room_rate), "line_items": items,
        "amount_claimed": amount, "documents_required": required,
        "documents_submitted": [d for d in got if d in required],
    }
