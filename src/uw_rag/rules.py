"""Deterministic pre-checks on a new claim, mirroring the policy wording.

GenAI is weak at date arithmetic and exhaustive checklists, so these facts are computed in code
and handed to the LLM as ground truth. The LLM then explains, prioritises and adds precedent.
"""
from datetime import date

BASE_DOCS = ["claim_form", "discharge_summary", "final_hospital_bill", "payment_receipts",
             "kyc_id_proof", "policy_copy", "cancelled_cheque"]                                   # Policy s.7.2
CONDITION_DOCS = {                                                        # Policy s.7.3
    "S72": ["fir_or_mlc_report", "xray_report"],
    "I21": ["ecg_report", "angiography_report", "cardiac_enzyme_report"],
    "C50": ["histopathology_report", "oncologist_treatment_plan"],
    "K35": ["ultrasound_report"], "K80": ["ultrasound_report"],
    "N20": ["ct_kub_report"], "A90": ["ns1_or_igm_lab_report", "platelet_count_reports"],
    "M17": ["xray_report", "implant_invoice_sticker"], "H25": ["iol_invoice_sticker"],
    "O80": ["antenatal_records"], "R10": ["investigation_reports"],
}
SPECIFIED_PREFIXES = ("H25", "N20", "K80", "M17", "K40")                 # Policy s.4.2
CHRONIC_PREFIXES = ("E11", "M17", "C50", "I10")                     # Policy s.4.1
NON_PAYABLE_WORDS = ("toiletr", "attendant food", "admission kit", "registration", "gloves")


# Reason code an expert would use when a check fails (IRDAI / NHCX standard codes)
CODE = {"Policy in force on admission": "IIB20", "Pre-existing disease waiting (36 months)": "Excl01",
        "Specified disease waiting (24 months)": "Excl02", "Initial 30-day waiting": "Excl03",
        "Maternity waiting (24 months)": "Excl18", "Cosmetic exclusion": "Excl08",
        "Active line of treatment": "Excl04", "Disclosure consistency": "IIB16",
        "Planned admission pre-authorised": "IIB20", "Filing within 30 days": "IIB20",
        "Room rent cap (1% SI/day)": "IIB20", "Sum insured balance": "IIB14",
        "Non-payable items": "IIB20", "Provider eligible": "Excl11", "Mandatory documents": ""}
PARTIAL = {"Room rent cap (1% SI/day)", "Sum insured balance", "Non-payable items"}  # deduct, don't reject


def _d(s: str) -> date:
    return date.fromisoformat(s)


def precheck(c: dict) -> list[dict]:
    """Return a list of findings: {check, result: PASS|FLAG, detail, clause}."""
    out = []

    def add(check, ok, detail, clause):
        out.append({"check": check, "result": "PASS" if ok else "FLAG", "detail": detail, "clause": clause,
                    "reason_code": "" if ok else CODE.get(check, "")})

    icd = c["diagnosis"]["icd10"]
    p = c["policy"]
    si = p["sum_insured"]
    admit, discharge = _d(c["admission_date"]), _d(c["discharge_date"])
    submitted, start, end = _d(c["submission_date"]), _d(p["policy_start"]), _d(p["policy_end"])
    policy_age = (admit - start).days

    required = BASE_DOCS + CONDITION_DOCS.get(icd[:3], [])
    if c["claim_type"] == "cashless" or c["amount_claimed"] > 150000:
        required.append("preauthorisation_approval")
    missing = [x for x in required if x not in c["documents_submitted"]]
    add("Mandatory documents", not missing,
        "Missing: " + ", ".join(missing) if missing else "All required documents present", "7.2/7.3/6.2")

    add("Policy in force on admission", start <= admit <= end,
        f"Policy {start} to {end}; admission {admit}", "8")
    if icd.startswith(CHRONIC_PREFIXES):
        add("Pre-existing disease waiting (36 months)", policy_age >= 1095,
            f"Policy age at admission {policy_age} days; {icd} is a chronic condition", "4.1")
    if icd.startswith(SPECIFIED_PREFIXES):
        add("Specified disease waiting (24 months)", policy_age >= 730, f"Policy age {policy_age} days", "4.2")
    add("Initial 30-day waiting", policy_age >= 30 or icd.startswith(("S", "T")), f"Policy age {policy_age} days", "4.4")
    if icd.startswith("O8"):
        add("Maternity waiting (24 months)", policy_age >= 730, f"Policy age {policy_age} days", "4.3")
    if icd.startswith("Z41"):
        add("Cosmetic exclusion", False, "Encounter coded as cosmetic surgery", "5.3")
    if icd.startswith("R"):
        add("Active line of treatment", False, "Diagnosis is a symptom code; check admission was not only for investigation", "5.1")
    notes = c.get("clinical_notes", "").lower()
    declared = c["policy"].get("declared_conditions", ["none"])
    if "known case" in notes and declared == ["none"]:
        add("Disclosure consistency", policy_age >= 1825,
            f"Clinical notes say '{c['clinical_notes']}' but proposal declared none; policy age {policy_age} days (moratorium 60 months)", "9.1")
    if "elective" in notes or "planned" in notes:
        has = "preauthorisation_approval" in c["documents_submitted"]
        add("Planned admission pre-authorised", has, "Planned admission; pre-auth " + ("present" if has else "absent"), "6.2")
    if c["claim_type"] == "reimbursement":
        lag = (submitted - discharge).days
        add("Filing within 30 days", lag <= 30, f"Submitted {lag} days after discharge", "7.1")
    cap = si * 0.01
    add("Room rent cap (1% SI/day)", c["room_rent_per_day"] <= cap,
        f"Rs {c['room_rent_per_day']:,.0f}/day vs cap Rs {cap:,.0f}/day", "3.2")
    balance = si - p.get("prior_claims_paid_this_year", 0)
    add("Sum insured balance", c["amount_claimed"] <= balance,
        f"Claimed Rs {c['amount_claimed']:,.0f} vs balance Rs {balance:,.0f}", "3.1")
    nonpay = [i["item"] for i in c["line_items"] if any(w in i["item"].lower() for w in NON_PAYABLE_WORDS)]
    add("Non-payable items", not nonpay, "Found: " + "; ".join(nonpay) if nonpay else "None found", "5.6")
    add("Provider eligible", "excluded" not in c["provider"]["name"].lower(),
        c["provider"]["name"], "1.5/5.2")
    return out
