"""Streamlit UI for the Health Underwriting RAG Assistant.   Run:  streamlit run app.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from uw_rag import llm  # noqa: E402
from uw_rag.kb import INDEX_DIR, build_index, load_claims  # noqa: E402
from uw_rag.pipeline import DEFAULT_QUESTION, parse_json, review  # noqa: E402

SAMPLE_QUESTIONS = [
    DEFAULT_QUESTION,
    "What parts of claims like this one should be rejected?",
    "Which documents should I ask the hospital for before deciding?",
    "How did senior underwriters handle similar claims, and what was paid?",
    "Is any deduction applicable on the bill, and how should it be calculated?",
]

st.set_page_config(page_title="Health Underwriting RAG Assistant", page_icon="🩺", layout="wide")
st.title("🩺 Health Underwriting RAG Assistant")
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
        labels = [f"{c['claim_id']} - {c['diagnosis']['description']} ({c['claim_type']})" for c in claims]
        qp = st.query_params  # e.g. ?claim=CLM-T0003&run=1 opens a claim and reviews it (handy for demos)
        start = next((i for i, c in enumerate(claims) if c["claim_id"] == qp.get("claim")), 0)
        idx = st.selectbox("New claim to review (held-out test claims)", range(len(claims)), index=start,
                           format_func=lambda i: labels[i])
        claim = {k: v for k, v in claims[idx].items() if k != "decision"}  # hide the answer key
        pasted = st.text_area("...or paste a claim JSON", height=80, placeholder='{"claim_id": ...}')
        if pasted.strip():
            claim = json.loads(pasted)
        with st.expander("Claim details"):
            st.json(claim)
        q = st.selectbox("Question", SAMPLE_QUESTIONS)
        q = st.text_input("Edit the question if you like", value=q)
        mode = llm.provider()
        st.info(f"LLM mode: **{mode}**" + ("  -  no API key needed: copy the prompt into ChatGPT below."
                                            if mode == "offline" else ""))
        go = st.button("Review claim", type="primary")

    if go or (qp.get("run") and "res" not in st.session_state):
        st.session_state["res"] = review(claim, q)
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
        st.subheader("3. Assistant answer" if res["provider"] != "offline" else "3. Rules-only draft (no LLM used)")
        show_answer(res["answer"])
        st.caption(f"Retrieval + checks latency {res['latency_s']} s  ·  prompt size ~{res['prompt_chars'] // 4:,} tokens")

        st.subheader("4. Try it in ChatGPT (no API key)")
        st.markdown("Copy the prompt (copy icon, top-right of the box), paste it into "
                    "[ChatGPT](https://chatgpt.com), then paste the JSON reply below.")
        st.code(res["system_prompt"] + "\n\n" + res["user_prompt"], language="markdown")
        reply = st.text_area("Paste ChatGPT's JSON reply here", height=120)
        if reply.strip():
            st.markdown("#### ChatGPT's review")
            show_answer(parse_json(reply))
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
