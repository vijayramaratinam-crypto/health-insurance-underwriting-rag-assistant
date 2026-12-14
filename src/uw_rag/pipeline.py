"""End-to-end flow:  new claim + question
   -> 1. rule pre-checks (code)
   -> 2. query construction from claim facts + flagged checks
   -> 3. hybrid retrieval of precedents and policy clauses
   -> 4. grounded, structured LLM answer (or an offline draft when no LLM is configured)
"""
import html
import json
import re
import time

from . import llm, prompts, retriever
from .kb import claim_to_text, policy_chunks
from .rules import PARTIAL, precheck

DEFAULT_QUESTION = "What parts of claims like this one should be rejected, and what information is missing?"


def build_query(claim: dict, checks: list[dict]) -> str:
    flags = "; ".join(f"{c['check']}: {c['detail']}" for c in checks if c["result"] == "FLAG")
    return (f"{claim['claim_type']} claim {claim['diagnosis']['description']} {claim['procedure']} "
            f"{flags or 'all checks passed'}")


def review(claim: dict, question: str = DEFAULT_QUESTION, k: int = 5, use_llm: bool = True) -> dict:
    t0 = time.time()
    checks = precheck(claim)
    query = build_query(claim, checks)
    precedents = retriever.search(query, k=k, doc_type="claim", icd10=claim["diagnosis"]["icd10"],
                                  exclude_id=claim.get("claim_id"))
    # Policy clauses: those named by flagged checks + top semantic matches for the question.
    flagged = {c["clause"].split("/")[0] for c in checks if c["result"] == "FLAG"}
    pol_by_clause = {p["meta"]["clause"]: p for p in policy_chunks()}
    policy = [pol_by_clause[c] for c in sorted(flagged) if c in pol_by_clause]
    for p in retriever.search(question + " " + query, k=3, doc_type="policy"):
        if p["id"] not in {x["id"] for x in policy}:
            policy.append(p)

    user = prompts.build_user_prompt(question, claim_to_text(claim, include_decision=False),
                                     checks, policy, precedents)
    if llm.provider() == "offline" or not use_llm:
        answer = offline_answer(checks, precedents)
    else:
        raw = llm.chat(prompts.SYSTEM, user)
        answer = parse_json(raw)
    return {"answer": answer, "prechecks": checks, "query": query,
            "precedents": [{"id": p["id"], "score": p["score"], "text": p["text"]} for p in precedents],
            "policy": [p["id"] for p in policy], "system_prompt": prompts.SYSTEM, "user_prompt": user,
            "prompt_chars": len(prompts.SYSTEM) + len(user),
            "latency_s": round(time.time() - t0, 2), "provider": llm.provider()}


def parse_json(raw: str) -> dict:
    """Parse an LLM reply into a dict. Tolerates what copy/paste from a chat UI adds:
    ```json fences, HTML entities (&#x20;), backslash line-continuations, escaped quotes,
    and the real object wrapped inside another object."""
    text = html.unescape(raw).replace(" ", " ")
    text = re.sub(r"```(?:json)?", "", text)
    text = re.sub(r"\\+[ \t]*\r?\n", "\n", text)          # trailing backslash continuations
    decoder, best = json.JSONDecoder(strict=False), None
    for variant in (text, text.replace('\\"', '"')):
        for m in re.finditer(r"\{", variant):                # try every '{' and keep the richest object
            try:
                obj, _ = decoder.raw_decode(variant, m.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and (best is None or len(obj) > len(best)):
                best = obj
        if best and len(best) > 1:
            return best
    return best or {"answer_to_question": raw}


def offline_answer(checks, precedents) -> dict:
    """No-LLM fallback: shows what the retrieval + rules layer alone produces."""
    flags = [c for c in checks if c["result"] == "FLAG"]
    gaps = [{"gap": f, "why_it_matters": "Required for adjudication", "clause": c["clause"],
             "precedent_claims": []}
            for c in flags if c["check"] == "Mandatory documents"
            for f in c["detail"].removeprefix("Missing: ").split(", ")]
    rej = [{"part": c["check"], "amount": None, "reason": c["detail"], "reason_code": c["reason_code"],
            "clause": c["clause"], "precedent_claims": [p["id"] for p in precedents[:2]]}
           for c in flags if c["check"] != "Mandatory documents"]
    hard = [r for r in rej if r["part"] not in PARTIAL]
    action = ("reject" if hard else "partially_approve" if rej else "raise_query" if gaps else "approve")
    return {"summary": f"{len(flags)} pre-check flag(s). LLM disabled (offline mode).",
            "information_gaps": gaps, "rejectable_parts": rej, "recommended_action": action,
            "confidence": "low", "human_review_needed": True,
            "answer_to_question": "Offline mode: set LLM_PROVIDER in .env for a reasoned answer."}
