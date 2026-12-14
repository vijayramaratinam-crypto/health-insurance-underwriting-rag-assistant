"""Faithfulness / citation checker for an LLM answer.

Every past-claim ID and policy clause the answer cites must exist in the context that was actually
given to the model (retrieved precedents, retrieved clauses, pre-check clauses). Anything else is
treated as a hallucinated citation."""
import json
import re

CLAIM_ID = re.compile(r"\bCLM-[A-Z]?\d{3,4}\b")
CLAUSE = re.compile(r"\b(\d{1,2}(?:\.\d{1,2})?)\b")


def _clauses(value) -> set[str]:
    return set(CLAUSE.findall(str(value)))


def citation_check(answer: dict, result: dict) -> dict:
    allowed_claims = {p["id"] for p in result["precedents"]}
    allowed_clauses = {c.removeprefix("POLICY-") for c in result["policy"]}
    for p in result["prechecks"]:
        allowed_clauses |= set(p["clause"].split("/"))

    cited_claims, cited_clauses = set(), set()
    for item in answer.get("information_gaps", []) + answer.get("rejectable_parts", []):
        cited_clauses |= _clauses(item.get("clause", ""))
        cited_claims |= set(CLAIM_ID.findall(json.dumps(item.get("precedent_claims", []))))
    cited_claims |= set(CLAIM_ID.findall(answer.get("answer_to_question", "") + answer.get("summary", "")))
    cited_claims.discard(result.get("claim_id", ""))  # mentioning the claim under review is fine

    bad_claims = sorted(cited_claims - allowed_claims)
    bad_clauses = sorted(cited_clauses - allowed_clauses)
    total = len(cited_claims) + len(cited_clauses)
    return {"citations": total, "invalid_claim_ids": bad_claims, "invalid_clauses": bad_clauses,
            "valid_rate": round(1 - (len(bad_claims) + len(bad_clauses)) / total, 3) if total else None}
