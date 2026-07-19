# Tech Note — 10-K Analyst RAG Chatbot

**Team 10:** Chengran Song, Fei Zhang, Jenelle Ma, Kevin Wang, Yiyuan Ning,
Zeyuan Wang

## 1. Approach

**Task.** A Streamlit chatbot over the FY2025 Form 10-K filings of Alphabet,
Amazon, and Microsoft, graded on ten peer-contributed competition questions.

**Architecture (RAG).**
- **Chunking:** RecursiveCharacterTextSplitter, **2000 chars / 250 overlap**.
  We started at the starter code's 500/50 and found financial tables were
  shredded — the table header, row labels, and numbers landed in different
  chunks. 1200/200 fixed prose questions; 2000/250 fixed table questions.
- **Embeddings:** OpenAI `text-embedding-3-small`, held fixed across every
  experiment so model comparisons isolate the generator.
- **Vector store:** FAISS, disk-cached keyed by (files, chunk settings,
  embedding model), so settings changes rebuild only when necessary.
- **Retrieval (the part that mattered most):**
  1. *Hybrid search* — BM25 keyword search fused with FAISS semantic search
     (reciprocal-rank fusion). Exact line items like "unearned revenue" or
     "income taxes paid, net of refunds" are keyword targets that pure
     embeddings miss.
  2. *Subquery decomposition* — one cheap LLM call rewrites a multi-company
     question into per-company queries using each company's own 10-K
     terminology (Microsoft says "Additions to property and equipment";
     Amazon says "Purchases of property and equipment").
  3. *Table-neighbor expansion* — every hit pulls in the rest of its page and
     the adjacent pages, so headers, units, and numbers arrive together.
  4. *Coverage check* — comparison questions verify every named company has
     evidence before the model may answer; missing companies trigger a retry.
- **Model:** **gpt-4.1-mini, temperature 0** — chosen by measurement, not
  preference (Section 3).
- **System prompt** (`system_prompt_v3.md`): per-company line-item vocabulary
  table; mandatory verbatim quoting of multi-year table rows with an explicit
  column check; a known-trap list (Microsoft's August 2024 segment recast,
  Amazon's technology-and-infrastructure line as an R&D proxy, paid-vs-payable
  tax line items); and calibrated abstention — a marked "not found" beats a
  confident substitute.
- **Forecast/advice policy:** the bot never gives investment advice. Forecast
  questions get a clearly-labeled *scenario estimate* that must state its
  method, check the base year for one-time items, and give a range, never a
  point.

## 2. Evaluation method

We replaced pass/fail regex checking with a **five-dimension weighted grader**
(0–100): numeric accuracy 40% (with rounding tolerance and unit
normalization), company coverage 20%, conclusion/ranking 20%, page + fiscal
year citations 10%, required caveats 10%. Two mechanisms we recommend to any
team grading financial extraction:

- **Trap values** — numbers that must *not* appear (the FY2023 capex column,
  the unearned-revenue figure). Hitting one caps the score at 35 regardless of
  everything else. This is the only mechanism that catches a perfectly
  formatted answer built on the wrong column.
- **Calibrated abstention** — an honest "not found" scores 40–55, above
  confident-wrong but never a pass, so optimizing the score can't teach the
  model to guess.

## 3. Results

| Configuration | Result on the 10 questions |
|---|---|
| Starter chatbot (semantic-only retrieval, 500-char chunks) | ~0/10 fully correct |
| + improved retrieval, prompt v3, graded answers (gpt-4.1-mini) | **98.3/100 mean, 0 misleading answers** |
| Same context, gemini-3.5-flash | 96.7/100 |
| Same context, gpt-4o-mini | 89.4/100 |

All three models answered from **identical retrieved context**, so the spread
above is purely the generator. Model choice moved the score by ~9 points;
retrieval engineering moved it by ~40. We chose gpt-4.1-mini for the top score
and half the latency of gemini-3.5-flash (13.9s vs 26.0s per answer).

## 4. Insights and failed approaches

1. **The starter had a real retrieval bug:** it embedded the entire prompt
   template — persona and chat history included — as the similarity-search
   query. Retrieval must see the raw question only.
2. **Our first eval run said everything was broken — the ruler was wrong.**
   Three of four "failures" were measurement errors: a divide-by-zero on a
   zero-valued trap; trap values legitimately appearing inside the verbatim
   table quotes our own prompt requires (the grader now scans only the model's
   prose); and Gemini answers truncated by a token cap that didn't account for
   its internal reasoning tokens. Lesson: debug the grader before the model.
3. **The one genuine model failure was subtle:** asked for cash "at the
   beginning of fiscal 2024," the model reasoned "beginning of 2024 = end of
   2023," then took the 2023 column of the beginning-of-period row — which is
   the beginning of *2023*. One added prompt line ("beginning-of-period rows
   need no column shift") fixed it. Trap values caught it; regex grading never
   would have.
4. **A judge LLM is not a substitute for a verified answer key.** Our earlier
   comparison scored answers with an LLM judge and produced plausible-looking
   scores on retrieval-broken answers.

## 5. Strengths and weaknesses

**Strengths:** near-perfect accuracy on multi-company numeric questions with
shown arithmetic and page citations; refuses to fabricate (forecasts, absent
companies, fake metrics); fast enough for live demo; fully reproducible eval.

**Weaknesses:** PyPDF linearizes tables, so extraction quality depends on
chunk geometry — a table-aware parser (pdfplumber / unstructured.io) is the
natural next step; company detection is keyword-based and misses uncommon
nicknames; scenario estimates depend on retrieval surfacing one-time items —
in testing it caught a $2.5B settlement but missed a large non-operating
investment gain disclosed in a note it didn't retrieve; figures that appear
only in exhibits far from semantically similar text can still be missed.
