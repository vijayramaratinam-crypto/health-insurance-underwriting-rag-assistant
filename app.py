"""Streamlit UI for the Health Insurance Underwriting RAG Assistant.   Run:  streamlit run app.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")
import os  # noqa: E402

try:  # Streamlit Community Cloud: the key lives in the app's Secrets, never in the repo
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:
    pass

from uw_rag import llm  # noqa: E402
from uw_rag.checks import citation_check  # noqa: E402
from uw_rag.kb import INDEX_DIR, build_index, load_claims  # noqa: E402
from ui_form import claim_entry_form  # noqa: E402
from uw_rag.pipeline import DEFAULT_QUESTION, parse_json, review  # noqa: E402

CACHE_DIR = ROOT / "eval" / "chatgpt_runs"  # saved real LLM reviews, served instantly for sample claims


def cached_answer(claim_id: str, question: str):
    f = CACHE_DIR / f"{claim_id}.json"
    if f.exists():
        run = json.loads(f.read_text(encoding="utf-8"))
        if run.get("question") == question:
            return run["answer"]
    return None

SAMPLE_QUESTIONS = [
    DEFAULT_QUESTION,
    "What parts of claims like this one should be rejected?",
    "Which documents should I ask the hospital for before deciding?",
    "How did senior underwriters handle similar claims, and what was paid?",
    "Is any deduction applicable on the bill, and how should it be calculated?",
]

st.set_page_config(page_title="Health Insurance Underwriting RAG Assistant", page_icon="🩺", layout="wide")
st.title("🩺 Health Insurance Underwriting RAG Assistant")
st.caption("Helps a new underwriter review a health claim, list information gaps and spot rejectable parts, "
           "grounded in 1,000 past expert decisions and the policy wording. Synthetic data, India (IRDAI) context.")

if not (INDEX_DIR / "chroma.sqlite3").exists():
    with st.spinner("First run: building the vector index (about 1 minute)..."):
        build_index()


@st.cache_data
def test_claims():
    return [json.loads(x) for x in (ROOT / "data/test/claims_test.jsonl").read_text(encoding="utf-8").splitlines()]


def show_answer(a: dict):
    c1, c2, c3 = st.columns(3)
    c1.metric("Recommended action", a.get("recommended_action", "-"))
    c2.metric("Confidence", a.get("confidence", "-"))
    c3.metric("Human review needed", "Yes" if a.get("human_review_needed") else "No")
    st.write(a.get("summary", ""))
    if a.get("information_gaps"):
        st.markdown("**Information gaps**")
        st.dataframe(a["information_gaps"], hide_index=True)
    if a.get("rejectable_parts"):
        st.markdown("**Rejectable / deductible parts**")
        st.dataframe(a["rejectable_parts"], hide_index=True)
    st.write(a.get("answer_to_question", ""))


tab_review, tab_kb = st.tabs(["Review a claim", "Knowledge base"])

with tab_review:
    left, right = st.columns([1, 1])
    with left:
        claims = test_claims()
        qp = st.query_params  # e.g. ?claim=CLM-T0003&run=1 opens a claim and reviews it (handy for demos)
        source = st.radio("Claim to review", ["Sample test claim", "Enter a new claim", "Paste JSON (advanced)"],
                          horizontal=True)
        claim = None
        if source == "Sample test claim":
            labels = [f"{c['claim_id']} - {c['diagnosis']['description']} ({c['claim_type']})" for c in claims]
            start = next((i for i, c in enumerate(claims) if c["claim_id"] == qp.get("claim")), 0)
            idx = st.selectbox("Held-out test claim", range(len(claims)), index=start, format_func=lambda i: labels[i])
            claim = {k: v for k, v in claims[idx].items() if k != "decision"}  # hide the answer key
        elif source == "Enter a new claim":
            st.caption("Fill in what the claim file says. In production these fields would be pre-filled "
                       "automatically from the uploaded PDFs (OCR + extraction).")
            new_claim = claim_entry_form()
            if new_claim:
                st.session_state["form_claim"] = new_claim
                st.success("Claim captured. Click **Review claim** below.")
            claim = st.session_state.get("form_claim")
        else:
            pasted = st.text_area("Paste a claim JSON (same format as data/test/claims_test.jsonl)", height=120)
            if pasted.strip():
                parsed = parse_json(pasted)
                missing = [k for k in ("claim_type", "diagnosis", "policy", "line_items", "documents_submitted")
                           if k not in parsed]
                if missing:
                    st.error("This JSON is missing: " + ", ".join(missing) + ". Tip: use 'Enter a new claim' instead.")
                else:
                    claim = parsed
        if claim is None:
            st.info("Choose or enter a claim to continue.")
            st.stop()
        with st.expander("Claim details"):
            st.json(claim)
        q = st.selectbox("Question", SAMPLE_QUESTIONS)
        q = st.text_input("Edit the question if you like", value=q)
        mode = llm.provider()
        if mode not in ("offline", "azure", "gemini", "openai", "ollama", "anthropic"):
            st.error(f"LLM_PROVIDER='{mode}' in .env is not recognised. Use gemini, azure, openai, ollama or offline.")
            st.stop()
        if mode == "offline" and not (ROOT / ".env").exists() and not os.getenv("LLM_PROVIDER"):
            st.warning("No .env file found next to app.py (Windows Notepad may have saved it as .env.txt). "
                       "Running without an LLM. (On Streamlit Cloud, set the key in the app's Secrets instead.)")
        st.info(f"LLM: **{mode}**" + (f" · model **{llm.model_name()}** (called automatically, limit {llm.DAILY_CAP} calls/day)"
                                       if mode != "offline" else " · no API key set: sample claims with a saved review "
                                       "still show it; otherwise copy the prompt into ChatGPT below."))
        if source == "Sample test claim" and cached_answer(claim.get("claim_id", ""), q) and mode != "offline":
            st.session_state["force_live"] = st.checkbox(
                f"Ask {mode} live instead of showing the saved review (free tiers are rate-limited)", value=False)
        else:
            st.session_state["force_live"] = False
        go = st.button("Review claim", type="primary")

    if go or (qp.get("run") and "res" not in st.session_state):
        msg = ("Checking rules and retrieving precedents..." if mode == "offline"
               else f"Asking {mode} ({llm.model_name()}) - usually 5-30 seconds...")
        cached = cached_answer(claim.get("claim_id", ""), q) if source == "Sample test claim" else None
        live = st.session_state.get("force_live", False)
        with st.spinner("Loading saved review..." if cached and not live else msg):
            res_new = review(claim, q, use_llm=not (cached and not live))
            if cached and not live:
                res_new["answer"], res_new["provider"] = cached, "cached"
            st.session_state["res"] = res_new
    res = st.session_state.get("res")
    if res:
        with right:
            st.subheader("1. Pre-checks (computed in code)")
            st.dataframe([{k: v for k, v in p.items()} for p in res["prechecks"]], hide_index=True)
            st.subheader("2. Retrieved evidence")
            st.caption(f"Search query: {res['query']}")
            st.write("Policy clauses: " + ", ".join(res["policy"]))
            for p in res["precedents"]:
                tag = "  ·  contrast case (different outcome)" if p.get("contrast") else ""
                with st.expander(f"{p['id']}  (RRF score {p['score']}){tag}"):
                    st.text(p["text"])
        st.subheader({"offline": "3. Rules-only draft (no LLM used)",
                      "cached": "3. Assistant answer (saved review from a real LLM run, shown instantly)"}
                     .get(res["provider"], f"3. Assistant answer ({res['provider']}, live)"))
        show_answer(res["answer"])
        if res["provider"] != "offline" and not res["answer"].get("summary", "").startswith("LLM call failed"):
            cc0 = citation_check(res["answer"], res)
            if cc0["invalid_claim_ids"] or cc0["invalid_clauses"]:
                st.error(f"Citation check: NOT in context: {cc0['invalid_claim_ids'] + cc0['invalid_clauses']}")
            elif cc0["citations"]:
                st.success(f"Citation check: all {cc0['citations']} cited clauses / past claims exist in the context given.")
        st.caption(f"Retrieval + checks latency {res['latency_s']} s  ·  prompt size ~{res['prompt_chars'] // 4:,} tokens")

        offline = res["provider"] == "offline"
        if offline:
            st.subheader("4. Try it in ChatGPT (no API key)")
        box = st.container() if offline else st.expander("Optional: compare with ChatGPT (copy-paste)")
        with box:
            st.markdown("Copy the prompt (copy icon, top-right of the box), paste it into "
                        "[ChatGPT](https://chatgpt.com), then paste the JSON reply below.")
            st.code(res["system_prompt"] + "\n\n" + res["user_prompt"], language="markdown")
            reply = st.text_area("Paste ChatGPT's JSON reply here", height=120)
            if reply.strip():
                st.markdown("#### ChatGPT's review")
                gpt = parse_json(reply)
                show_answer(gpt)
                cc = citation_check(gpt, res)
                if cc["valid_rate"] is None:
                    st.warning("Citation check: the answer cites no clauses or past claims.")
                elif cc["invalid_claim_ids"] or cc["invalid_clauses"]:
                    st.error(f"Citation check: {cc['citations']} citations, NOT in context: "
                             f"{cc['invalid_claim_ids'] + cc['invalid_clauses']}")
                else:
                    st.success(f"Citation check: all {cc['citations']} cited clauses / past claims exist in the context given.")
            if reply.strip() and st.button("Save this ChatGPT review to eval/chatgpt_runs/"):
                out = ROOT / "eval" / "chatgpt_runs" / f"{res['claim_id']}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({"claim_id": res["claim_id"], "question": q, "answer": gpt,
                                           "citation_check": cc, "context": {k: res[k] for k in ("precedents", "policy", "prechecks")}},
                                          indent=2), encoding="utf-8")
                st.success(f"Saved {out.name}. Run `python eval/score_chatgpt_runs.py` after a few claims.")
        truth = next((c["decision"] for c in test_claims() if c["claim_id"] == claim.get("claim_id")), None)
        if truth:
            with st.expander("Compare with the expert underwriter's actual decision (answer key)"):
                st.json(truth)

with tab_kb:
    kb = load_claims()
    st.metric("Past claims in KB", len(kb))
    a, b = st.columns(2)
    a.bar_chart(Counter(c["decision"]["status"] for c in kb))
    b.bar_chart(Counter(c["decision"]["scenario_tag"] for c in kb))
    st.markdown("**Sample KB record**")
    st.json(kb[0])
