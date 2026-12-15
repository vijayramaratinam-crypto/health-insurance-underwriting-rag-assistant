"""Build the Solution Design Document (docs/Solution_Design_Document.docx).
Evaluation numbers are read from eval/ so the report always matches the code.
Convert to PDF:  soffice --headless --convert-to pdf --outdir docs docs/Solution_Design_Document.docx
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
ev = json.loads((ROOT / "eval/results_offline.json").read_text(encoding="utf-8"))["summary"]
ablation = [l for l in (ROOT / "eval/retrieval_ablation.md").read_text(encoding="utf-8").splitlines() if l.startswith("| claim")]

doc = Document()
for s in doc.sections:
    s.top_margin = s.bottom_margin = Cm(2)
    s.left_margin = s.right_margin = Cm(2)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
st.paragraph_format.space_after = Pt(4)
NAVY = RGBColor(0x1F, 0x4E, 0x79)


def add_link(par, url, text):
    """Real clickable hyperlink (python-docx has no high-level API for this)."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    r_id = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    for tag, val in (("w:color", "0563C1"), ("w:u", "single")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        rpr.append(el)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    par._p.append(link)


LIVE = "https://health-insurance-underwriting-rag-assistant-2s45qodkp5sakhksf6.streamlit.app"
REPO = "https://github.com/vijayramaratinam-crypto/health-insurance-underwriting-rag-assistant"


def H(text, level=1):
    h = doc.add_heading(text, level)
    for r in h.runs:
        r.font.color.rgb = NAVY
    h.paragraph_format.space_before = Pt(8 if level == 1 else 4)
    h.paragraph_format.space_after = Pt(3)


def P(text, bold_lead=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    return p


def B(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)
        p.paragraph_format.space_after = Pt(1)


def T(header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for i, c in enumerate(row.cells):
            if widths:
                c.width = Cm(widths[i])
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


# ---------------------------------------------------------------- Title
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Health Insurance Underwriting RAG Assistant")
r.bold, r.font.size, r.font.color.rgb = True, Pt(20), NAVY
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run("Solution Design Document  |  Assignment - Generative AI: Pre-Trained Models\n"
          "Job: Insurance Underwriter (Health)  |  Task: review submitted documents and list information gaps").italic = True
for label, url in (("Live demo (no setup): ", LIVE), ("Repository: ", REPO)):
    lp = doc.add_paragraph()
    lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lp.paragraph_format.space_after = Pt(0)
    lp.add_run(label).bold = True
    add_link(lp, url, url)
doc.add_paragraph().paragraph_format.space_after = Pt(0)

# ---------------------------------------------------------------- 1
H("1. Executive summary")
P("A new health-insurance underwriter must check every submitted claim against the policy wording, spot missing "
  "documents and identify which parts of the claim are not payable. Experts do this from years of precedent; new "
  "joiners do not have it. I designed a Retrieval-Augmented Generation (RAG) assistant that retrieves how expert "
  "underwriters decided similar past claims, combines this with the relevant policy clauses and code-verified facts, "
  "and drafts a cited, structured review: information gaps, rejectable or deductible parts with standard reason codes, "
  "a recommended action and a human-review flag. A working prototype (Python, ChromaDB, Streamlit, Google Gemini) and a "
  "1,000-claim Indian knowledge base are published on GitHub.")
P("Mostly (80% or more). ", "Verdict - can GenAI help with this task?  ")
P("GenAI (with retrieval and simple rule checks) can do most of the reading, cross-checking and drafting. "
  "The final decision, anything requiring judgement on medical necessity or fraud, and accountability to the "
  "customer and regulator stay with the human underwriter.")
T(["GenAI CAN do", "GenAI can NOT (reliably) do"], [
    ["Read a claim and compare documents against the policy checklist", "Take legal / financial responsibility for a rejection"],
    ["Find similar past claims and explain how experts decided them", "Verify authenticity of documents or detect forged bills on its own"],
    ["Draft gap lists and query letters in plain English", "Exact date / amount arithmetic without tools (I compute these in code)"],
    ["Map issues to policy clauses and standard IRDAI reason codes", "Judge borderline medical necessity as a doctor would"],
    ["Summarise long discharge summaries; answer 'how was this handled before?'", "Know rules that are not in its KB (new circulars, insurer-specific endorsements)"],
], widths=[8.5, 8.5])

# ---------------------------------------------------------------- 2
H("2. How to build it: from scratch, fine-tune, or prompt + RAG?")
T(["Option", "Assessment", "Decision"], [
    ["Train an LLM from scratch", "Needs billions of tokens and large GPU budgets; no benefit for a document-review task.", "Rejected"],
    ["Fine-tune a model on past claims", "Teaches style, not facts; must retrain whenever the policy changes; poor traceability; claims data is sensitive.", "Not now (later: small fine-tune for output format)"],
    ["Prompting only", "Model does not know this insurer's wording or precedents, so it would hallucinate.", "Insufficient alone"],
    ["Prompting + RAG + rule tools", "Knowledge stays in an updatable KB; every answer cites its sources; cheap; works with any pre-trained LLM.", "Chosen"],
], widths=[4, 10, 3])

# ---------------------------------------------------------------- 3
H("3. Knowledge base (KB) and sample query format")
P("Real claim files with underwriter notes are confidential, and no public Indian claim-level dataset exists. I therefore "
  "built a synthetic but standards-grounded KB with a reproducible generator (scripts/generate_kb.py):")
B([("Reason codes: ", "IRDAI standard exclusion codes as published in the ABDM/NHCX FHIR value set (e.g. Excl01 Pre-existing "
    "diseases, Excl02 Specified-disease waiting, Excl08 Cosmetic, IIB14 Sum insured exhausted, IIB16 Suppression of material information)."),
   ("Rules: ", "a 20-clause policy wording modelled on the IRDAI Master Circular on Health Insurance (2024): 36-month PED waiting, "
    "24-month specified-disease and maternity waiting, 30-day initial waiting, 1% room-rent cap with proportionate deduction, "
    "pre-authorisation, 30-day filing limit, 60-month moratorium, IRDAI hospital definition."),
   ("Clinical and cost data: ", "ICD-10 diagnoses; indicative Indian private-hospital costs in INR; 14 cities; 4 plans (Rs 3-25 lakh)."),
   ("Size and mix: ", "1,000 past claims covering 14 conditions and 16 decision patterns (30% clean approvals, plus missing documents, "
    "PED, waiting periods, room-rent cap, non-payable items, SI exhaustion, lapse, non-disclosure, excluded providers, etc.). "
    "A separate held-out test set of 40 claims (different seed) is used only for evaluation.")])
P("KB record format (one JSON line per past claim; abridged):", None)
code = doc.add_paragraph()
code.add_run('{"claim_id": "CLM-0042", "policy": {"plan": "Classic", "sum_insured": 500000, "policy_start": "2021-06-03",\n'
             ' "policy_end": "2025-06-03", "prior_claims_paid_this_year": 0, "declared_conditions": ["none"]},\n'
             ' "member": {"age": 61, "gender": "F", "city": "Pune"}, "provider": {"name": "...", "network": true},\n'
             ' "claim_type": "cashless", "admission_date": "...", "discharge_date": "...", "submission_date": "...",\n'
             ' "diagnosis": {"icd10": "M17.11", "description": "Primary osteoarthritis, right knee"}, "procedure": "Total knee replacement",\n'
             ' "clinical_notes": "...", "room_rent_per_day": 4800, "line_items": [{"item": "Room rent", "amount": 24000}, ...],\n'
             ' "amount_claimed": 351200, "documents_required": [...], "documents_submitted": [...],\n'
             ' "decision": {"status": "rejected | approved | partially_approved | query_raised", "amount_approved": 0,\n'
             '   "reason_codes": [{"code": "Excl02", "description": "Specified disease/procedure waiting period"}],\n'
             '   "information_gaps": [...], "underwriter_rationale": "TKR is on the specified-disease list ... (Policy 4.2)"}}').font.size = Pt(7.5)
P(bold_lead="Query format. ", text="Input = (a) the new claim in the same JSON format without the decision block (built by the app's entry form; in production by OCR extraction) and (b) a free-text question. Output = a JSON object: summary, information_gaps[gap, why, clause, "
  "precedent_claims], rejectable_parts[part, amount, reason, reason_code, clause, precedent_claims], recommended_action, "
  "confidence, human_review_needed, answer_to_question. Sample queries supported:")
B(["\"What parts of claims like this one should be rejected?\" (assignment sample query)",
   "\"What information is missing, and which documents should I ask the hospital for before deciding?\"",
   "\"How did senior underwriters handle similar claims, and what was paid?\"",
   "\"Is any deduction applicable on this bill, and how should it be calculated?\""])

# ---------------------------------------------------------------- 4
H("4. Overall solution design")
doc.add_picture(str(ROOT / "docs/architecture.png"), width=Cm(17))
T(["Component", "Choice (and why)"], [
    ["Language / UI", "Python 3.11; Streamlit web app (fast to build, easy for evaluators to run)"],
    ["Chunking", "One past claim = one chunk (keeps the case and its decision together); one policy clause = one chunk; metadata: ICD-10, status, reason codes, claim type"],
    ["Embeddings", "all-MiniLM-L6-v2 via ChromaDB's local ONNX runtime: free, CPU-only, no data leaves the machine"],
    ["Vector store + keyword index", "ChromaDB (persistent, cosine) + BM25 (rank_bm25); fused with Reciprocal Rank Fusion"],
    ["Rule engine", "Plain Python pre-checks for documents, dates, waiting periods, caps and balances (deterministic, auditable)"],
    ["LLM", "Prototype: Google Gemini (gemini-flash-latest, free tier), called directly by the app at temperature 0. No key: the app shows the grounded prompt for ChatGPT copy-paste. Production: Azure OpenAI (data residency, no retention). OpenAI and local Ollama also supported; switching is a .env change."],
    ["Evaluation", "Held-out synthetic test set with known expert decisions; scripted metrics; retrieval ablation"],
], widths=[4, 13])
P(bold_lead="Estimating success. ", text="Offline (before go-live): retrieval hit@5 and precision@5 against the expert decision pattern; "
  "missing-document recall; agreement of recommended action and reason code with the expert; faithfulness (every cited claim "
  "ID / clause exists in the context, checked by script or an LLM-as-judge); answer format validity. Online (pilot with "
  "shadow mode): turnaround time per claim, share of first-time-complete query letters, underwriter override rate, "
  "rejections later reversed by grievance or Ombudsman, and new-joiner time-to-proficiency. Go-live gate: action agreement "
  ">= 90% and zero uncited rejections on a 200-claim real, de-identified sample reviewed by senior underwriters.")

# ---------------------------------------------------------------- 5
H("5. Prompt design and RAG effectiveness enhancements")
B([("Role prompting: ", "\"You are an assistant to a junior health insurance underwriter...\" sets audience, task and tone."),
   ("Grounding and refusal: ", "use ONLY the supplied context; otherwise reply \"insufficient evidence in KB\"; never invent clauses, codes, amounts or claim IDs."),
   ("Tool-computed facts: ", "date arithmetic, document checklists and caps are computed in code and injected as VERIFIED PRE-CHECKS (a ReAct/tool-use idea without agent loops), removing the LLM's weakest skill."),
   ("Few-shot via retrieval (in-context learning): ", "the top-5 similar past claims with expert rationales act as dynamic worked examples."),
   ("Structured output: ", "a JSON schema makes answers machine-checkable and easy to display; temperature 0 for consistency."),
   ("Citation demand + self-check: ", "every gap / rejection must cite a clause and precedent IDs; the model silently verifies citations before answering."),
   ("Hallucination check: ", "a citation checker flags any clause or claim ID in the answer that was not in the supplied context; shown live in the app."),
   ("Safety policy in the prompt: ", "prefer 'raise query' over 'reject' when only information is missing; flag human review for any rejection or amount > Rs 1.5 lakh.")])
P("", bold_lead="RAG enhancements:")
B([("Query construction (query rewriting): ", "the search query is built from claim facts plus the FLAGGED pre-checks, so retrieval looks for claims with the same problem, not just the same disease."),
   ("Hybrid search: ", "dense embeddings capture meaning; BM25 captures exact terms (ICD-10 codes, 'room rent', 'pre-authorisation'); fused with RRF."),
   ("Metadata boost: ", "same diagnosis family precedents get a small score boost; self-matches are excluded."),
   ("Targeted policy retrieval: ", "clauses named by flagged checks are always included, plus top semantic matches for the question."),
   ("Outcome diversity (contrast case): ", "if all top-5 precedents share one outcome, the 5th is swapped for the best-ranked precedent with a different outcome, so the model must explain which cases the new claim really resembles. This raised hit@5 from 0.80 to 0.90."),
   ("Case-level chunking: ", "a decision is never split from its facts, avoiding 'orphan' rationales.")])
P("Measured effect (retrieval ablation on the 40 held-out claims; precision@5 = share of the 5 retrieved precedents with "
  "the same decision pattern as the test claim):", None)
T(["Query", "Retriever", "Diagnosis boost", "Precision@5"], [l.strip("|").split("|") for l in ablation], widths=[6, 3, 3.5, 3])
P("Adding flagged checks to the query nearly doubles retrieval precision (0.29 -> 0.55-0.61). BM25 is strongest on this "
  "templated synthetic text; I keep hybrid as default because real, free-text discharge summaries favour dense retrieval. "
  "Further options from the literature: cross-encoder re-ranking, HyDE, multi-query expansion, GraphRAG over clause "
  "cross-references, and corrective RAG (re-retrieve when confidence is low).")

# ---------------------------------------------------------------- 6
H("6. Trying it out and results")
P("The prototype is deployed on Streamlit Community Cloud (https://health-insurance-underwriting-rag-assistant-2s45qodkp5sakhksf6.streamlit.app), so evaluators can try it with no setup; it also runs locally with `streamlit run app.py`. The underwriter picks a sample claim or enters a new one in a "
  "plain form (dropdowns, dates, amounts and a document checklist, with friendly validation), so nobody has to write JSON; "
  "the form builds the claim record behind the scenes. In production these fields would be pre-filled automatically: "
  "uploaded PDFs and scans pass through OCR (e.g. Azure Document Intelligence) and an LLM extraction step into the same "
  "schema, and the underwriter only confirms or corrects them. The underwriter then picks a question; the app "
  "shows the pre-checks, the retrieved precedents and clauses, and the answer generated by Google Gemini (gemini-flash-latest, "
  "free tier, called directly with a key in .env), with a live citation check. Without a key, the app shows the exact grounded "
  "prompt for copy-paste into ChatGPT; I used this as an independent second LLM to cross-check (screenshots in the appendix). "
  "Azure OpenAI is the intended production deployment; switching provider is a one-line .env change.")
T(["Metric (40 held-out claims, rules + retrieval layer)", "Result"], [
    ["Retrieval hit@5 (>=1 precedent with the same decision pattern)", ev["retrieval_hit@k"]],
    ["Retrieval precision@5", ev["retrieval_precision@k"]],
    ["Problem claims with >=1 pre-check flag (recall)", ev["flag_recall"]],
    ["Clean claims wrongly flagged", ev["clean_false_flag_rate"]],
    ["Recommended action = expert action", ev["action_accuracy"]],
    ["Reason code = expert reason code", ev["reason_code_accuracy"]],
    ["Missing documents listed as gaps (recall)", ev["missing_doc_recall"]],
    ["Average latency of retrieval + checks (CPU laptop)", f"{ev['avg_latency_s']} s"],
], widths=[12, 5])
gpt = ROOT / "eval/chatgpt_results.md"
if gpt.exists():
    lines = gpt.read_text(encoding="utf-8").splitlines()
    P("End-to-end test with ChatGPT (cross-check). ", None).runs[0].bold = True
    P("I reviewed five held-out claims covering different decision patterns in ChatGPT with the app's grounded prompt; "
      "I saved the replies from the app and scored them with eval/score_chatgpt_runs.py against the expert answer key. The "
      "citation checker (src/uw_rag/checks.py) verifies that every clause and past-claim ID ChatGPT cited was actually "
      "in the context it was given (a direct hallucination test).")
    T([h.strip() for h in lines[0].strip("|").split("|")],
      [[v.strip() for v in l.strip("|").split("|")] for l in lines[2:] if l.startswith("| CLM")], size=8)
    P(lines[-1].replace("**", ""))
    if any("CLM-T0024 | non_disclosure | reject | raise_query" in l for l in lines):
        P("The one disagreement (CLM-T0024, undeclared diabetes): ChatGPT found the non-disclosure, cited IIB16 and clause "
          "9.1, and flagged human review, but asked for the proposal form and past treatment records before rejecting, "
          "where the expert rejected directly. This is the more cautious step my prompt asks for (rule 4) and arguably "
          "fairer, since a repudiation for non-disclosure must be evidenced; it shows why the human keeps the final say.")
gem = ROOT / "eval/results_gemini_subset.json"
if gem.exists():
    g = json.loads(gem.read_text(encoding="utf-8"))
    g["rows"] = [r for r in g["rows"] if not r.get("llm_error")]  # API errors are not Gemini answers
if gem.exists() and g["rows"]:
    P("End-to-end test with Gemini (automatic). ", None).runs[0].bold = True
    P("The same claims run automatically through the app's Gemini integration (python eval/run_eval.py --claims ...):")
    T(["Claim", "Pattern", "Expert action", "Gemini action", "Agree", "Code cited", "Valid citations"],
      [[r["claim_id"], r["pattern"], r["expert"], r["assistant"], "yes" if r["correct"] else "no",
        "-" if r.get("code_cited") is None else ("yes" if r["code_cited"] else "no"),
        f"{r['citations'] - len(r['invalid_citations'])}/{r['citations']}"] for r in g["rows"]], size=8)
P("Honest reading: the rule layer scores near-perfectly because the synthetic KB was generated from the same policy rules. "
  "On real claims the rules would only cover the structured part; the value of the LLM is in reading free text, explaining "
  "decisions with precedent, and drafting queries. These numbers are a regression baseline, not a claim of real-world accuracy.")

# ---------------------------------------------------------------- 7
H("7. Limitations, risks and mitigations")
T(["Area", "Limitation / risk", "Mitigation"], [
    ["Data", "KB is synthetic: real claims are messier (scanned PDFs, handwriting, Hindi/regional text, conflicting dates).", "Pilot on de-identified real claims; add OCR/IDP (e.g. Azure Document Intelligence) before the pipeline."],
    ["Hallucination", "LLM may invent a clause, code or precedent, or misstate amounts.", "Grounding prompt, verified facts from code, JSON schema, citation check script, temperature 0."],
    ["Over-reliance", "New staff may accept suggestions blindly (automation bias), leading to wrongful rejections.", "Advisory only; human_review_needed flag; mandatory reviewer sign-off; track override rate."],
    ["Regulatory", "IRDAI requires reasons for repudiation, timelines (cashless 1 h / discharge 3 h) and fair treatment; DPDP Act 2023 governs health data.", "Cited reasons in every output; audit log; Indian-region hosting; no PHI to consumer ChatGPT or free-tier Gemini, whose prompts may be used for product improvement (use Azure OpenAI with no data retention)."],
    ["Bias", "Precedents can carry past inconsistent or biased decisions (e.g. by age, city, hospital).", "Periodic bias audit by segment; curate KB; remove protected attributes from retrieval text."],
    ["Freshness", "Policy wording and circulars change; KB can go stale.", "Version policy chunks by effective date; re-index on change; retrieve by policy version."],
    ["Response time", "Retrieval ~0.5 s; LLM adds ~3-10 s per claim (longer for local models on CPU).", "Small/fast models, caching, async batch pre-review for reimbursement claims."],
    ["Rate limits", "Free tiers throttle hard: in testing, Gemini's free tier returned 503 (overloaded) and 429 (quota) errors after a few calls, even with retries.", "Paid / provisioned capacity (Azure OpenAI quota) in production; retries with backoff; queueing; the app falls back to a rules-only draft instead of failing."],
    ["TCO", "Per review ~2.5-3k prompt + ~0.5k output tokens: well under one US cent with a small hosted model (verify current prices). Main costs are integration, OCR, hosting, monitoring and SME time to curate the KB.", "Start with open-source embeddings + vector DB (zero licence cost); pay-per-use LLM; scale later."],
    ["Coverage", "Cannot judge medical necessity, fraud or forged documents; KB covers 14 conditions only.", "Route such cases to medical and SIU teams; grow KB from real decisions with feedback loop."],
    ["Security", "Prompt injection via text inside uploaded documents.", "Treat document text as data, delimit it, strip instructions, output schema validation."],
], widths=[2.4, 7.3, 7.3], size=8.5)

# ---------------------------------------------------------------- 8
H("8. Conclusion")
P("Prompt engineering plus RAG over expert precedents, backed by simple code checks, lets a pre-trained LLM do most (80%+) "
  "of the reading, cross-checking and drafting for claim review, while keeping every statement traceable to a policy clause "
  "or past decision. The human underwriter stays in control of the decision. Next steps: real de-identified data, OCR "
  "intake, Azure OpenAI deployment, LLM-as-judge faithfulness scoring, and a feedback loop that adds every reviewed claim to the KB.")
for label, url in (("Live demo (no setup): ", LIVE), ("Repository: ", REPO)):
    add_link(P("", bold_lead=label), url, url)

# ---------------------------------------------------------------- Appendix
doc.add_page_break()
H("Appendix - Screenshots of the working solution")
shots = [("review_non_disclosure.png", "App (no-key view) on a non-disclosure case: pre-checks flag an undeclared chronic condition; precedents and clause 9.1 retrieved."),
         ("chatgpt_answer.png", "Grounded prompt pasted into ChatGPT and its structured answer."),
         ("chatgpt_in_app.png", "ChatGPT's reply rendered in the app with the citation check and the expert's decision for comparison."),
         ("gemini_live.png", "Live deployed app (Streamlit Community Cloud) with Gemini answering live on CLM-T0001: raise query, matching the expert."),
         ("review_room_rent.png", "Room-rent cap case: proportionate deduction identified (partially approve).")]
shots = [(i, c) for i, c in shots if (ROOT / "docs/screenshots" / i).exists()]
shots = [x for x in shots if x[0] != "review_room_rent.png" or len(shots) < 4][:4]  # keep appendix within 3 pages
for n, (img, cap) in enumerate(shots, 1):
    cap = f"A{n}. {cap}"
    f = ROOT / "docs/screenshots" / img
    if f.exists():
        from PIL import Image
        w, h = Image.open(f).size
        doc.add_picture(str(f), **({"width": Cm(17)} if w > h else {"height": Cm(20.5)}))
        P(cap).runs[0].italic = True

out = ROOT / "docs" / "Solution_Design_Document.docx"
doc.save(out)
print("Saved", out)
