"""Evaluate the assistant on held-out test claims (data/test/claims_test.jsonl).

Metrics
  retrieval_hit@k        share of test claims where >=1 retrieved precedent has the same decision pattern
  retrieval_precision@k  share of retrieved precedents with the same decision pattern
  flag_recall            non-clean claims where the pre-checks raised >=1 flag
  clean_false_flag_rate  clean claims wrongly flagged
  action_accuracy        recommended_action matches the expert decision
  reason_code_accuracy   (LLM mode) a cited reason code matches the expert's code
  missing_doc_recall     missing documents that appear in the answer's information gaps
Run:  python eval/run_eval.py            (uses LLM_PROVIDER from .env; 'offline' = rules + retrieval only)
      python eval/run_eval.py --claims CLM-T0001,CLM-T0003,CLM-T0012,CLM-T0015,CLM-T0024 --sleep 5
            (a few claims through the LLM, pausing between calls to stay inside free-tier rate limits)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from uw_rag.checks import citation_check  # noqa: E402
from uw_rag.pipeline import review  # noqa: E402

ACTION = {"approved": "approve", "partially_approved": "partially_approve",
          "rejected": "reject", "query_raised": "raise_query"}


def main(k: int = 5, ids: list[str] | None = None, sleep: float = 0.0):
    claims = [json.loads(x) for x in (ROOT / "data/test/claims_test.jsonl").read_text(encoding="utf-8").splitlines()]
    if ids:
        claims = [c for c in claims if c["claim_id"] in ids]
    scen_of = {json.loads(x)["claim_id"]: json.loads(x)["decision"]["scenario_tag"]
               for x in (ROOT / "data/kb/claims.jsonl").read_text(encoding="utf-8").splitlines()}
    rows, m = [], {"hit": 0, "prec": 0.0, "flag_ok": 0, "nonclean": 0, "clean": 0, "clean_flag": 0,
                   "action": 0, "code_ok": 0, "code_n": 0, "doc_hit": 0, "doc_n": 0, "latency": 0.0}
    from uw_rag import llm
    total = len(claims)
    for i, c in enumerate(claims, 1):
        truth = c.pop("decision")
        print(f"{i}/{total} {c['claim_id']} " + ("asking " + llm.provider() + " (up to 60 s)..." if llm.provider() != "offline"
                                                 else "rules + retrieval..."), end=" ", flush=True)
        r = review(c, k=k)
        if sleep:
            time.sleep(sleep)
        cc = citation_check(r["answer"], r)
        a = r["answer"]
        same = [scen_of.get(p["id"]) == truth["scenario_tag"] for p in r["precedents"]]
        m["hit"] += any(same)
        m["prec"] += sum(same) / max(len(same), 1)
        flags = [x for x in r["prechecks"] if x["result"] == "FLAG"]
        if truth["scenario_tag"] == "clean_approve":
            m["clean"] += 1
            m["clean_flag"] += bool(flags)
        else:
            m["nonclean"] += 1
            m["flag_ok"] += bool(flags)
        err = a.get("summary", "").startswith("LLM call failed")
        ok = (not err) and a.get("recommended_action", "").startswith(ACTION[truth["status"]])
        m["action"] += ok
        if truth["reason_codes"]:
            m["code_n"] += 1
            cited = json.dumps(a.get("rejectable_parts", []))
            m["code_ok"] += any(rc["code"] in cited for rc in truth["reason_codes"])
        missing = set(c["documents_required"]) - set(c["documents_submitted"])
        gap_text = json.dumps(a.get("information_gaps", [])).lower()
        m["doc_n"] += len(missing)
        m["doc_hit"] += sum(d.replace("_", " ") in gap_text.replace("_", " ") for d in missing)
        m["latency"] += r["latency_s"]
        rows.append({"claim_id": c["claim_id"], "pattern": truth["scenario_tag"],
                     "expert": truth["status"], "assistant": a.get("recommended_action"),
                     "correct": ok, "flags": [f["check"] for f in flags],
                     "precedents_same_pattern": sum(same), "expert_codes": [x["code"] for x in truth["reason_codes"]],
                     "code_cited": any(x["code"] in json.dumps(a) for x in truth["reason_codes"]) if truth["reason_codes"] else None,
                     "citations": cc["citations"], "invalid_citations": cc["invalid_claim_ids"] + cc["invalid_clauses"],
                     "llm_error": err})
        print(f"-> {a.get('recommended_action')} (expert: {ACTION[truth['status']]})"
              + ("  [LLM ERROR: " + a["summary"][:120] + "]" if rows[-1]["llm_error"] else ""), flush=True)
        write(m, rows, r["provider"], k, ids, quiet=True)  # partial results survive Ctrl+C
    write(m, rows, r["provider"], k, ids)


def write(m, rows, provider, k, ids, quiet=False):
    n = len(rows)
    summary = {
        "provider": provider, "n_test_claims": n, "k": k,
        "retrieval_hit@k": round(m["hit"] / n, 3), "retrieval_precision@k": round(m["prec"] / n, 3),
        "flag_recall": round(m["flag_ok"] / max(m["nonclean"], 1), 3),
        "clean_false_flag_rate": round(m["clean_flag"] / max(m["clean"], 1), 3),
        "action_accuracy": round(m["action"] / n, 3),
        "reason_code_accuracy": round(m["code_ok"] / max(m["code_n"], 1), 3),
        "missing_doc_recall": round(m["doc_hit"] / max(m["doc_n"], 1), 3),
        "avg_latency_s": round(m["latency"] / n, 2),
        "llm_errors (excluded from action accuracy as wrong)": sum(r.get("llm_error", False) for r in rows),
    }
    out = ROOT / "eval" / f"results_{provider}{'_subset' if ids else ''}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    if quiet:
        return
    print(json.dumps(summary, indent=2))
    print(f"Saved {out.relative_to(ROOT)}")
    for row in rows:
        if not row["correct"] or row.get("llm_error"):
            print("MISS", row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", help="comma-separated test claim IDs (default: all 40)")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to pause between LLM calls")
    a = ap.parse_args()
    main(ids=a.claims.split(",") if a.claims else None, sleep=a.sleep)
