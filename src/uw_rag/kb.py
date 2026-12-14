"""Load the Knowledge Base, turn it into retrievable chunks, and build the indexes.

Two chunk types:
  * claim   – one past claim + its expert decision rendered as text (keeps the case intact)
  * policy  – one clause (a "###" section) of the policy wording
Each chunk carries metadata used for filtering and citation.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "data" / "kb"
INDEX_DIR = ROOT / ".index"


def claim_to_text(c: dict, include_decision: bool = True) -> str:
    """Render a claim as compact natural-language text (what gets embedded)."""
    p, d = c["policy"], c.get("decision", {})
    missing = sorted(set(c["documents_required"]) - set(c["documents_submitted"]))
    lines = [
        f"Claim {c['claim_id']}: {c['claim_type']} claim, {c['diagnosis']['description']} "
        f"(ICD-10 {c['diagnosis']['icd10']}), procedure: {c['procedure']}.",
        f"Member age {c['member']['age']} {c['member']['gender']}, {c['member']['city']}; plan {p['plan']} "
        f"SI Rs {p['sum_insured']:,}; policy {p['policy_start']} to {p['policy_end']}; prior paid this year "
        f"Rs {p['prior_claims_paid_this_year']:,.0f}; declared conditions: {', '.join(p.get('declared_conditions', []))}.",
        f"Provider {c['provider']['name']} (network={c['provider']['network']}). Admitted {c['admission_date']}, "
        f"discharged {c['discharge_date']}, submitted {c['submission_date']}.",
        f"Clinical notes: {c.get('clinical_notes', '')}",
        f"Claimed Rs {c['amount_claimed']:,.0f}; room rent Rs {c['room_rent_per_day']:,.0f}/day. Line items: "
        + "; ".join(f"{i['item']} Rs {i['amount']:,.0f}" for i in c["line_items"]) + ".",
        f"Documents missing: {', '.join(missing) if missing else 'none'}.",
    ]
    if include_decision and d:
        codes = ", ".join(f"{x['code']} ({x['description']})" for x in d["reason_codes"]) or "none"
        lines.append(f"DECISION: {d['status']} (approved Rs {d['amount_approved']:,.0f}); reason codes: {codes}.")
        if d["information_gaps"]:
            lines.append("Information gaps: " + "; ".join(d["information_gaps"]) + ".")
        lines.append("Underwriter rationale: " + d["underwriter_rationale"])
    return "\n".join(lines)


def load_claims(path: Path = KB_DIR / "claims.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def policy_chunks(path: Path = KB_DIR / "policy_wording.md") -> list[dict]:
    """One chunk per clause: every '##'/'###' block that has body text (not just a heading)."""
    chunks, section = [], ""
    for block in re.split(r"\n(?=#{2,3} )", path.read_text(encoding="utf-8"))[1:]:
        lines = block.strip().splitlines()
        head = lines[0].lstrip("# ").strip()
        if block.startswith("## "):
            section = head
        if len([x for x in lines[1:] if x.strip()]) == 0:
            continue
        clause = head.split(" ")[0].rstrip(".") if head[0].isdigit() else head.split(" ")[0] + "-" + head.split(" ")[1]
        chunks.append({"id": f"POLICY-{clause}", "text": f"[{section}] {block.strip()}",
                       "meta": {"type": "policy", "clause": clause}})
    return chunks


def all_chunks() -> list[dict]:
    out = []
    for c in load_claims():
        d = c["decision"]
        out.append({"id": c["claim_id"], "text": claim_to_text(c), "meta": {
            "type": "claim", "status": d["status"], "icd10": c["diagnosis"]["icd10"],
            "claim_type": c["claim_type"], "reason_codes": ",".join(x["code"] for x in d["reason_codes"]),
            "scenario": d["scenario_tag"]}})
    return out + policy_chunks()


def build_index():
    """Embed every chunk into a persistent ChromaDB collection (local ONNX MiniLM embeddings)."""
    import chromadb
    chunks = all_chunks()
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    try:
        client.delete_collection("uw_kb")
    except Exception:
        pass
    col = client.create_collection("uw_kb", metadata={"hnsw:space": "cosine"})
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            metadatas=[c["meta"] for c in chunks])
    print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
