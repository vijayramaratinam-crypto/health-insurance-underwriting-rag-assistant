"""Retrieval ablation: dense vs BM25 vs hybrid (RRF), with and without the same-diagnosis boost.
Metric: precision@5 = share of retrieved precedents whose decision pattern matches the test claim's."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uw_rag import retriever  # noqa: E402
from uw_rag.pipeline import build_query  # noqa: E402
from uw_rag.rules import precheck  # noqa: E402

claims = [json.loads(x) for x in (ROOT / "data/test/claims_test.jsonl").read_text(encoding="utf-8").splitlines()]
scen = {json.loads(x)["claim_id"]: json.loads(x)["decision"]["scenario_tag"]
        for x in (ROOT / "data/kb/claims.jsonl").read_text(encoding="utf-8").splitlines()}
rows = []
for query_kind in ("claim facts only", "claim facts + pre-check flags"):
    for mode in ("dense", "bm25", "hybrid"):
        for boost in (False, True):
            p = 0.0
            for c in claims:
                checks = precheck(c) if "flags" in query_kind else [{"result": "PASS"}]
                q = build_query(c, checks)
                res = retriever.search(q, k=5, mode=mode, icd10=c["diagnosis"]["icd10"] if boost else None)
                p += sum(scen[r["id"]] == c["decision"]["scenario_tag"] for r in res) / 5
            rows.append((query_kind, mode, boost, round(p / len(claims), 3)))
print("| Query | Retriever | Diagnosis boost | Precision@5 |\n|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {'yes' if r[2] else 'no'} | {r[3]} |")
