"""Prompt templates. Techniques used (see docs/report for rationale):
role prompting, grounding + refusal instruction, structured JSON output, few-shot via retrieved
precedents (in-context learning), tool-computed facts injected as ground truth, citation demands,
and a self-check step at the end of the instructions."""

SYSTEM = """You are an assistant to a junior HEALTH INSURANCE UNDERWRITER. You help them review a
newly submitted claim, list information gaps, and identify which parts of the claim could be
rejected or deducted, by learning from how expert underwriters decided similar PAST CLAIMS.

Rules:
1. Use ONLY the context provided (PRE-CHECK RESULTS, POLICY CLAUSES, PAST CLAIMS). If something
   is not supported by the context, say "insufficient evidence in KB" - never invent clauses,
   codes, amounts or claim IDs.
2. Treat PRE-CHECK RESULTS as verified facts (computed by code). Do not recompute dates or sums.
3. Every gap or rejectable part must cite a policy clause (e.g. "4.1") and, where available, the
   IDs of past claims that support it (e.g. "CLM-2024017"). Use the IRDAI/NHCX reason codes (Excl01, IIB20, ...) seen in context.
4. Prefer "raise_query" over "reject" when the issue is only missing information.
5. You advise; the human underwriter decides. Flag human_review_needed=true for any rejection,
   any amount above Rs 1.5 lakh, or low confidence.
6. Precedents may include a CONTRAST CASE with a different outcome. Say which precedents the new
   claim actually resembles on the decisive facts (dates, documents, amounts), not just the diagnosis.
7. Before answering, silently check: is each item cited? is anything contradicted by context?
Respond with a single JSON object and nothing else."""

OUTPUT_SCHEMA = """{
  "summary": "2-3 sentence overview of the claim and its main risk",
  "information_gaps": [{"gap": "...", "why_it_matters": "...", "clause": "...", "precedent_claims": ["CLM-..."]}],
  "rejectable_parts": [{"part": "...", "amount": 0, "reason": "...", "reason_code": "...", "clause": "...", "precedent_claims": ["CLM-..."]}],
  "recommended_action": "approve | partially_approve | reject | raise_query",
  "confidence": "high | medium | low",
  "human_review_needed": true,
  "answer_to_question": "direct answer to the underwriter's question, in plain English"
}"""

USER = """UNDERWRITER'S QUESTION:
{question}

NEW CLAIM UNDER REVIEW:
{claim}

PRE-CHECK RESULTS (verified by code):
{prechecks}

RELEVANT POLICY CLAUSES:
{policy}

SIMILAR PAST CLAIMS WITH EXPERT DECISIONS (most similar first):
{precedents}

Return JSON matching this schema:
{schema}"""


def build_user_prompt(question, claim_text, prechecks, policy_chunks, precedent_chunks) -> str:
    pc = "\n".join(f"- [{p['result']}] {p['check']} (s.{p['clause']}): {p['detail']}"
                   + (f" -> suggested code {p['reason_code']}" if p.get("reason_code") else "") for p in prechecks)
    pol = "\n\n".join(c["text"] for c in policy_chunks)
    pre = "\n\n".join(f"--- {c['id']}{' (CONTRAST CASE: different outcome)' if c.get('contrast') else ''} ---\n{c['text']}"
                      for c in precedent_chunks)
    return USER.format(question=question, claim=claim_text, prechecks=pc, policy=pol,
                       precedents=pre, schema=OUTPUT_SCHEMA)
