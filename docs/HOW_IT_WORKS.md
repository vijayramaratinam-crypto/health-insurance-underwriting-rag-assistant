# How it works: a plain-English tour

This page walks through the project in the order the data flows. Read it alongside the code.

## The idea in one paragraph
A new underwriter gets a claim and asks: *"What here should be rejected, and what is missing?"* An expert would remember similar past cases and check the policy. The assistant does the same thing in three steps. First, **code checks** the hard facts, such as dates, documents and limits. Second, **search** finds the most similar past claims and the relevant policy clauses. Third, an **LLM** (Google Gemini) reads all of this and writes a cited review. The human still decides.

## 1. The knowledge base: `data/kb/`
| File | What it is |
|---|---|
| `policy_wording.md` | **The policy document.** It has 20 numbered clauses, such as 4.1 for the pre-existing disease waiting period and 3.2 for the room-rent cap. It is modelled on IRDAI's 2024 rules. Every decision in the KB cites these clause numbers. |
| `claims.jsonl` | 1,000 past claims, one JSON record per line. Each record holds the claim facts (plan, dates, diagnosis, bill line items, documents) plus a `decision` block: the status, the amount paid, the IRDAI reason code, the information gaps and the expert's rationale. |

All of this is synthetic. It is created by `scripts/generate_kb.py`, which picks one of 16 *decision patterns* for each claim. Examples are "clean approval", "missing documents", "pre-existing disease inside the waiting period" and "room rent above cap". It then builds a consistent claim and the matching expert decision. Because the generator uses a fixed random seed, running it again gives exactly the same data.

`data/test/claims_test.jsonl` holds 40 *new* claims made with a different seed. The app lets you review them, and the evaluation uses them. Their decisions act as the answer key, and the app hides them from the pipeline.

## 2. Indexing: `src/uw_rag/kb.py`
- Each past claim is turned into a short paragraph of text, and that paragraph is one **chunk**. Each policy clause is also one chunk.
- Every chunk is converted into an **embedding**, a list of 384 numbers that captures its meaning. The model used is all-MiniLM-L6-v2, which runs locally for free. The embeddings are stored in **ChromaDB**, a vector database, in the `.index/` folder.

## 3. The review pipeline: `src/uw_rag/pipeline.py` → `review()`
1. **Pre-checks** (`rules.py`). Plain Python checks about 12 rules: whether documents are missing, whether the policy was in force, the waiting periods, the filing delay, the room-rent cap, the remaining sum insured, non-payable items, the provider and disclosure. Each check returns PASS or FLAG, with the clause and the reason code. LLMs are poor at date arithmetic, so code does it.
2. **Query.** The search text is built from the claim's diagnosis plus any **flagged** checks. That way the search finds past claims with the *same problem*, not only the same disease.
3. **Retrieval** (`retriever.py`). Two searches run:
   - a *meaning* search over the embeddings in ChromaDB;
   - a *keyword* search (BM25), which is good at exact terms such as "M17.11" or "room rent".

   The two ranked lists are merged with **Reciprocal Rank Fusion** (RRF). Past claims with the same diagnosis get a small bonus. If all top 5 results have the same outcome (for example, all rejected), the 5th is replaced by the best **contrast case** with a different outcome.
4. **Prompt** (`prompts.py`). The prompt combines the rules for the LLM, the new claim, the verified pre-checks, the policy clauses and the 5 precedents. It also gives the exact JSON format to answer in.
5. **LLM** (`llm.py`). The app uses **Google Gemini** (`gemini-flash-latest`, free tier). It sends the prompt automatically using `GEMINI_API_KEY` from `.env`, waits up to 60 seconds, and shows a clear error if the call fails. With no key (`LLM_PROVIDER=offline`), the app shows a rules-only draft plus the prompt for you to paste into ChatGPT. For production, set `LLM_PROVIDER=azure` to use Azure OpenAI. OpenAI and local Ollama also work.

## 4. The app: `app.py`
Streamlit turns the pipeline into a web page. First you choose a claim: a **sample test claim**, **Enter a new claim** (a simple form in `ui_form.py` with dropdowns, dates, amounts and a document checklist, plus friendly error messages), or **Paste JSON** (advanced). The review then has four parts:
1. the pre-checks;
2. the retrieved evidence (precedents and clauses);
3. Gemini's answer, with a citation check from `checks.py` that confirms every cited clause or claim ID was really in the context (a rules-only draft if there is no key);
4. the prompt for ChatGPT, plus a box for pasting ChatGPT's reply back in. This part is folded away when Gemini is set up.

The **"Compare with the expert's actual decision"** section shows the answer key for test claims.

## 5. Evaluation: `eval/`
- `run_eval.py` reviews all 40 test claims and compares the results with the answer key. It measures how often a precedent with the same pattern was found (hit@5), how many of the 5 precedents match (precision@5), whether the recommended action and reason code match the expert's, and how many missing documents were caught.
- `retrieval_ablation.py` compares meaning search, keyword search and the hybrid. It shows that adding the flagged checks to the query almost doubles precision.

**Why does the rules layer score 100%?** The synthetic data was generated from the same rules, so the checks always agree with it. That is a known limitation, and the report says so. On real claims, the LLM's job is the part rules can't do: reading free-text notes, comparing with precedents, explaining decisions and drafting queries.

## 6. The report: `scripts/build_report.py`
This script builds `docs/Solution_Design_Document.docx` and reads the metrics straight from `eval/`, so the numbers always match the code. Convert it to PDF with Word ("Save as PDF") or LibreOffice.

## Glossary
- **RAG (Retrieval-Augmented Generation):** search first, then let the LLM answer using only what was found.
- **Embedding:** numbers that represent meaning. Similar texts get similar numbers.
- **BM25:** classic keyword search scoring.
- **RRF:** a simple way to merge two ranked lists.
- **PED:** pre-existing disease.
- **SI:** sum insured.
- **IRDAI reason codes:** standard codes for why a claim is not paid, such as `Excl01`.
