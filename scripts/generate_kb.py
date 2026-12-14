"""Generate the synthetic Knowledge Base (KB): past Indian retail health-insurance claims and
the decisions expert underwriters took on them.

Grounding (all public):
  * Rejection / deduction codes: IRDAI standard exclusion codes as published in the ABDM / NHCX
    FHIR value set "ndhm-claim-exclusion" (Excl01..Excl18, IIB13..IIB20).
  * Rules: IRDAI Master Circular on Health Insurance (2024) - e.g. PED waiting max 36 months,
    standard hospital definition, cashless timelines - written up in data/kb/policy_wording.md.
  * Diagnoses: ICD-10. Costs: indicative Indian private-hospital package ranges (INR).
No real person or claim is represented. Deterministic for a given seed.

Run:  python scripts/generate_kb.py                                # KB: 1000 claims, seed 42
      python scripts/generate_kb.py --n 40 --seed 7 --prefix CLM-T --out data/test/claims_test.jsonl
"""
import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "kb" / "claims.jsonl"

REASON = {  # ABDM/NHCX claim-exclusion codes (IRDAI standard)
    "Excl01": "Pre-Existing Diseases", "Excl02": "Specified disease/procedure waiting period",
    "Excl03": "30-day waiting period", "Excl04": "Investigation Evaluation",
    "Excl08": "Cosmetic or plastic Surgery", "Excl11": "Excluded Providers",
    "Excl18": "Maternity Expenses", "IIB14": "Sum insured exhausted",
    "IIB16": "Suppression of Material Information",
    "IIB20": "Not covered under the Terms and Conditions of the contract",
}

# (icd10, diagnosis, procedure, base cost INR, length of stay days)
CONDITIONS = [
    ("K35.80", "Acute appendicitis", "Laparoscopic appendectomy", 85000, 3),
    ("I21.4", "NSTEMI myocardial infarction", "PTCA with drug-eluting stent", 250000, 5),
    ("K80.20", "Gallstones without obstruction", "Laparoscopic cholecystectomy", 110000, 2),
    ("M17.11", "Primary osteoarthritis, right knee", "Total knee replacement", 300000, 5),
    ("H25.11", "Age-related nuclear cataract, right eye", "Phacoemulsification with IOL", 45000, 0),
    ("J18.9", "Pneumonia, unspecified organism", "Inpatient IV antibiotic therapy", 75000, 5),
    ("A90", "Dengue fever", "Inpatient supportive care with platelet monitoring", 55000, 4),
    ("S72.001A", "Fracture of neck of right femur", "Hip hemiarthroplasty", 280000, 6),
    ("E11.65", "Type 2 diabetes with hyperglycaemia", "Inpatient glycaemic stabilisation", 50000, 3),
    ("N20.0", "Kidney stone", "Ureteroscopic lithotripsy (URSL)", 95000, 2),
    ("O80", "Normal delivery", "Vaginal delivery", 60000, 2),
    ("C50.911", "Malignant neoplasm of right breast", "Chemotherapy cycle (day care)", 100000, 0),
    ("Z41.1", "Cosmetic surgery encounter", "Rhinoplasty (cosmetic)", 120000, 1),
    ("R10.4", "Abdominal pain, unspecified", "Admission for investigations", 40000, 2),
]
BY_ICD = {c[0]: c for c in CONDITIONS}
CHRONIC = {"E11.65", "M17.11", "C50.911"}                   # PED-prone (36 months)
SPECIFIED = {"H25.11", "N20.0", "K80.20", "M17.11"}         # specified-disease list (24 months)

BASE_DOCS = ["claim_form", "discharge_summary", "final_hospital_bill", "payment_receipts",
             "kyc_id_proof", "policy_copy", "cancelled_cheque"]
COND_DOCS = {
    "S72": ["fir_or_mlc_report", "xray_report"],
    "I21": ["ecg_report", "angiography_report", "cardiac_enzyme_report"],
    "C50": ["histopathology_report", "oncologist_treatment_plan"],
    "K35": ["ultrasound_report"], "K80": ["ultrasound_report"],
    "N20": ["ct_kub_report"], "A90": ["ns1_or_igm_lab_report", "platelet_count_reports"],
    "M17": ["xray_report", "implant_invoice_sticker"], "H25": ["iol_invoice_sticker"],
    "O80": ["antenatal_records"], "R10": ["investigation_reports"],
}
PLANS = {"Basic": 300000, "Classic": 500000, "Premier": 1000000, "Elite": 2500000}
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata",
          "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore", "Nagpur", "Coimbatore"]
HOSPITALS = [("Apex Multispeciality Hospital", True), ("City Care Hospital", True),
             ("Lifeline Medical Centre", True), ("Sanjeevani Hospital", True),
             ("Shree Krishna Nursing Home", False), ("Metro Speciality Clinic", False)]

SCENARIOS = [  # (weight, tag)
    (30, "clean_approve"), (10, "missing_docs"), (7, "ped_waiting"), (5, "specified_waiting"),
    (3, "initial_30day"), (5, "no_preauth"), (4, "cosmetic"), (5, "late_filing"),
    (6, "room_rent_cap"), (6, "non_payable_items"), (4, "si_exhausted"), (3, "maternity_waiting"),
    (3, "policy_lapsed"), (4, "investigation_only"), (3, "excluded_provider"), (3, "non_disclosure"),
]


def inr(x: float) -> str:
    return f"Rs {x:,.0f}"


def make_claim(i: int, prefix: str) -> dict:
    scen = random.choices([s for _, s in SCENARIOS], [w for w, _ in SCENARIOS])[0]
    pool = {"cosmetic": ["Z41.1"], "maternity_waiting": ["O80"], "investigation_only": ["R10.4"],
            "ped_waiting": sorted(CHRONIC), "specified_waiting": sorted(SPECIFIED),
            "non_disclosure": ["E11.65", "I21.4"], "initial_30day": ["J18.9", "A90", "N20.0"]}
    icd = random.choice(pool.get(scen, [c[0] for c in CONDITIONS if c[0] not in ("Z41.1", "R10.4")]))
    _, dx, proc, cost, stay = BY_ICD[icd]

    amount_target = cost * random.uniform(0.8, 1.4)
    plan = random.choice([p for p in PLANS if PLANS[p] >= amount_target * 1.5] or ["Elite"])
    si = PLANS[plan]
    admit = date(2023, 4, 1) + timedelta(days=random.randint(0, 900))
    age_days = {"ped_waiting": (60, 1000), "specified_waiting": (60, 700), "initial_30day": (3, 29),
                "maternity_waiting": (60, 700), "non_disclosure": (400, 1700)}.get(scen, (1100, 3000))
    policy_start = admit - timedelta(days=random.randint(*age_days))
    policy_end = policy_start + timedelta(days=365 * ((admit - policy_start).days // 365 + 1))
    if scen == "policy_lapsed":
        policy_end = admit - timedelta(days=random.randint(31, 90))  # beyond 30-day grace
    discharge = admit + timedelta(days=stay)

    hosp, network = random.choice(HOSPITALS)
    if scen == "excluded_provider":
        hosp, network = "Wellness Day Care (insurer-excluded provider)", False
    claim_type = "cashless" if network and random.random() < 0.65 else "reimbursement"
    if scen == "late_filing":
        claim_type = "reimbursement"
    lag = random.randint(45, 120) if scen == "late_filing" else random.randint(2, 25)
    submitted = discharge + timedelta(days=lag)

    room_cap = si * 0.01
    room_rate = round(room_cap * (random.uniform(1.5, 2.5) if scen == "room_rent_cap" else random.uniform(0.4, 0.95)), -2)
    items = [{"item": "Room rent", "category": "room", "amount": room_rate * max(stay, 1)},
             {"item": proc, "category": "procedure", "amount": round(amount_target * 0.5, -2)},
             {"item": "Pharmacy & consumables", "category": "pharmacy", "amount": round(amount_target * 0.2, -2)},
             {"item": "Investigations", "category": "diagnostics", "amount": round(amount_target * 0.12, -2)}]
    if scen == "non_payable_items":
        items.append({"item": "Toiletries, attendant food, admission kit, gloves", "category": "non_payable",
                      "amount": float(random.choice([1800, 2400, 3150, 4200]))})
    amount = float(sum(x["amount"] for x in items))

    required = BASE_DOCS + COND_DOCS.get(icd[:3], [])
    if claim_type == "cashless" or amount > 150000:
        required = required + ["preauthorisation_approval"]
    submitted_docs = list(required)
    if scen == "missing_docs":
        candidates = [d for d in required if d not in ("claim_form", "policy_copy")]
        submitted_docs = [d for d in required if d not in random.sample(candidates, k=random.randint(1, 3))]
    if scen == "no_preauth":
        if "preauthorisation_approval" not in required:
            required.append("preauthorisation_approval")
        submitted_docs = [d for d in required if d != "preauthorisation_approval"]
    missing = [d for d in required if d not in submitted_docs]
    prior_paid = round(si - random.uniform(0.1, 0.5) * amount, -3) if scen == "si_exhausted" else 0.0
    declared = ["none"] if scen == "non_disclosure" else random.choice([["none"], ["hypertension"], ["hypothyroidism"], ["none"]])
    pol_days = (admit - policy_start).days

    status, approved, codes, gaps, note = "approved", amount, [], [], ""
    if scen == "clean_approve":
        note = ("All mandatory documents present; diagnosis, line items and treatment are consistent; "
                "admission within policy period; no waiting period or exclusion applies.")
    elif scen == "missing_docs":
        status, approved = "query_raised", 0.0
        gaps = [f"Missing {d.replace('_', ' ')}" for d in missing]
        note = "File incomplete. Single consolidated query raised to member/hospital; claim to be re-assessed on receipt."
    elif scen == "ped_waiting":
        status, approved, codes = "rejected", 0.0, ["Excl01"]
        gaps = ["Past consultation papers / prescriptions for the condition", "Treating doctor's certificate on date of first diagnosis"]
        note = (f"Policy only {pol_days} days old. {dx} is a chronic condition; records indicate diagnosis before "
                "inception. Falls within 36-month pre-existing disease waiting period (Policy 4.1).")
    elif scen == "specified_waiting":
        status, approved, codes = "rejected", 0.0, ["Excl02"]
        note = f"{proc} is on the specified-disease list with a 24-month waiting period; policy age {pol_days} days (Policy 4.2)."
    elif scen == "initial_30day":
        status, approved, codes = "rejected", 0.0, ["Excl03"]
        note = f"Illness-related admission {pol_days} days after first inception; 30-day initial waiting applies (non-accident) (Policy 4.4)."
    elif scen == "no_preauth":
        status, approved, codes = "rejected", 0.0, ["IIB20"]
        gaps = ["Pre-authorisation approval or emergency admission note"]
        note = ("Planned procedure without the required pre-authorisation and no emergency documented "
                "(Policy 6.2). May be reconsidered if emergency is evidenced.")
    elif scen == "cosmetic":
        status, approved, codes = "rejected", 0.0, ["Excl08"]
        note = "Cosmetic procedure; not for reconstruction after accident, burns or cancer (Policy 5.3)."
    elif scen == "late_filing":
        status, approved, codes = "rejected", 0.0, ["IIB20"]
        gaps = ["Written reason for delayed submission with supporting proof"]
        note = (f"Reimbursement documents filed {lag} days after discharge vs 30-day limit (Policy 7.1). "
                "Delay can be condoned if genuine hardship is documented; otherwise reject.")
    elif scen == "room_rent_cap":
        ratio = room_cap / room_rate
        deductible = sum(x["amount"] for x in items if x["category"] in ("room", "procedure", "diagnostics"))
        approved = round(amount - deductible * (1 - ratio), -1)
        status, codes = "partially_approved", ["IIB20"]
        note = (f"Room rent {inr(room_rate)}/day exceeds cap {inr(room_cap)}/day (1% of SI). Proportionate deduction "
                f"(ratio {ratio:.2f}) applied to room, procedure and investigation charges; pharmacy/consumables excluded "
                "from proportionate deduction (Policy 3.2).")
    elif scen == "non_payable_items":
        np_amt = items[-1]["amount"]
        approved, status, codes = amount - np_amt, "partially_approved", ["IIB20"]
        note = f"Non-payable items ({inr(np_amt)}) deducted as per Annexure A list of non-medical expenses."
    elif scen == "si_exhausted":
        approved, status, codes = max(si - prior_paid, 0.0), "partially_approved", ["IIB14"]
        note = f"Prior claims paid this policy year {inr(prior_paid)}; only balance sum insured {inr(approved)} payable (Policy 3.1)."
    elif scen == "maternity_waiting":
        status, approved, codes = "rejected", 0.0, ["Excl18"]
        note = f"Maternity covered only after 24 months continuous cover; policy age {pol_days} days (Policy 4.3)."
    elif scen == "policy_lapsed":
        status, approved, codes = "rejected", 0.0, ["IIB20"]
        gaps = ["Renewal premium receipt covering date of admission"]
        note = "Policy expired before admission and was not renewed within the 30-day grace period (Policy 8)."
    elif scen == "investigation_only":
        status, approved, codes = "rejected", 0.0, ["Excl04"]
        gaps = ["Treating doctor's justification for inpatient admission", "Active line of treatment evidence"]
        note = "Admission primarily for evaluation/investigation with no active treatment; vitals stable (Policy 5.1)."
    elif scen == "excluded_provider":
        status, approved, codes = "rejected", 0.0, ["Excl11"]
        note = "Provider is on the insurer's excluded-provider list / does not meet IRDAI hospital definition (Policy 1.5, 5.2)."
    elif scen == "non_disclosure":
        status, approved, codes = "rejected", 0.0, ["IIB16"]
        gaps = ["Proposal form health declaration", "Earlier treatment records referenced in discharge summary"]
        note = ("Discharge summary notes the condition as 'known case for 6 years' but the proposal declared no illness. "
                "Material non-disclosure (Policy 9.1); refer to senior underwriter as policy is within the 60-month moratorium.")

    return {
        "claim_id": f"{prefix}{i:04d}",
        "policy": {"policy_id": f"HP{random.randint(10**7, 10**8 - 1)}", "plan": plan, "sum_insured": si,
                   "policy_start": str(policy_start), "policy_end": str(policy_end),
                   "prior_claims_paid_this_year": prior_paid, "declared_conditions": declared},
        "member": {"age": random.randint(22, 38) if icd == "O80" else random.randint(5, 78),
                   "gender": "F" if icd in ("O80", "C50.911") else random.choice(["M", "F"]),
                   "city": random.choice(CITIES)},
        "provider": {"name": hosp, "network": network},
        "claim_type": claim_type,
        "admission_date": str(admit), "discharge_date": str(discharge), "submission_date": str(submitted),
        "diagnosis": {"icd10": icd, "description": dx}, "procedure": proc,
        "clinical_notes": ("Known case of the condition for 6 years." if scen == "non_disclosure" else
                           "Admitted for evaluation; vitals stable throughout." if scen == "investigation_only" else
                           "Elective, planned admission." if scen == "no_preauth" else "As per discharge summary."),
        "room_rent_per_day": room_rate, "line_items": items, "amount_claimed": amount,
        "documents_required": required, "documents_submitted": submitted_docs,
        "decision": {"status": status, "amount_approved": round(approved, 2),
                     "reason_codes": [{"code": c, "description": REASON[c]} for c in codes],
                     "information_gaps": gaps, "underwriter_rationale": note, "scenario_tag": scen},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", default="CLM-")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    random.seed(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for i in range(1, a.n + 1):
            f.write(json.dumps(make_claim(i, a.prefix)) + "\n")
    print(f"Wrote {a.n} claims -> {a.out}")


if __name__ == "__main__":
    main()
