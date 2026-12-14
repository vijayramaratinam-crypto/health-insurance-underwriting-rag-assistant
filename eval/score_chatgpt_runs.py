"""Score the ChatGPT reviews saved from the app (eval/chatgpt_runs/*.json) against the expert answer key.
Writes eval/chatgpt_results.md (table used in the report)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTION = {"approved": "approve", "partially_approved": "partially_approve",
          "rejected": "reject", "query_raised": "raise_query"}
truth = {json.loads(x)["claim_id"]: json.loads(x)["decision"]
         for x in (ROOT / "data/test/claims_test.jsonl").read_text(encoding="utf-8").splitlines()}

rows, agree, code_ok, code_n, valid, cites = [], 0, 0, 0, 0, 0
for f in sorted((ROOT / "eval/chatgpt_runs").glob("*.json")):
    run = json.loads(f.read_text(encoding="utf-8"))
    t, a, cc = truth[run["claim_id"]], run["answer"], run["citation_check"]
    ok = str(a.get("recommended_action", "")).startswith(ACTION[t["status"]])
    agree += ok
    codes = [c["code"] for c in t["reason_codes"]]
    hit = any(c in json.dumps(a) for c in codes) if codes else None
    if codes:
        code_n += 1
        code_ok += bool(hit)
    n_bad = len(cc["invalid_claim_ids"]) + len(cc["invalid_clauses"])
    cites += cc["citations"]
    valid += cc["citations"] - n_bad
    rows.append(f"| {run['claim_id']} | {t['decision_pattern'] if 'decision_pattern' in t else t['scenario_tag']} | {ACTION[t['status']]} "
                f"| {a.get('recommended_action')} | {'yes' if ok else 'no'} | {', '.join(codes) or '-'} "
                f"| {'-' if hit is None else 'yes' if hit else 'no'} | {cc['citations'] - n_bad}/{cc['citations']} |")
n = len(rows)
md = ["| Claim | Pattern | Expert action | ChatGPT action | Agree | Expert code | Code cited | Valid citations |",
      "|---|---|---|---|---|---|---|---|", *rows, "",
      f"**Action agreement {agree}/{n}; reason-code agreement {code_ok}/{code_n}; "
      f"citations found in context {valid}/{cites} ({valid / max(cites, 1):.0%}).**"]
(ROOT / "eval/chatgpt_results.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
