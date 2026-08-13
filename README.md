# 10-K Analyst — RAG chatbot for the FY2025 Alphabet, Amazon & Microsoft 10-Ks

A Streamlit chatbot that answers financial questions about the latest Form 10-K
filings of Alphabet (Google), Amazon, and Microsoft, with exact figures, shown
arithmetic, and per-page citations.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Paste your OpenAI API key in the sidebar (or `export OPENAI_API_KEY=...`).
The key is never stored in code or on disk. The first run embeds the three
filings from `PDFs/` (a few minutes); afterwards the index loads from
`.faiss_cache/` instantly.

## Example queries

The bot is built for factual, multi-company questions over the three filings.
Some that exercise its retrieval and trap-handling:

- "What was each company's capital expenditure in its most recent fiscal year?"
  (tests the per-company line-item vocabulary and fiscal-year mismatch)
- "Rank the three by R&D spending."
  (surfaces the caveat that Amazon has no separate R&D line)
- "What were Microsoft's segment revenues in the FY2025 10-K?"
  (returns recast figures, flagged as recast)
- "Compare Alphabet's and Microsoft's most recent net income."
  (prompts the operating-income caveat on Alphabet's equity gains)

Each answer shows the verbatim line item, the fiscal year and page, the
arithmetic, and any applicable caveat.

## Architecture

| Layer | Choice | Why |
|---|---|---|
| LLM | **gpt-4.1-mini**, temperature 0 | Won a 3-model comparison (vs gpt-4o-mini, gemini-3.5-flash) on identical retrieved context: mean 98.3/100 vs 96.7 and 89.4, at half Gemini's latency |
| Embeddings | text-embedding-3-small | Fixed across all experiments so model comparisons isolate the generator |
| Vector store | FAISS, disk-cached, keyed by (files, chunk settings, embedding model) | |
| Chunking | 2000 chars / 250 overlap | 10-K financial tables get shredded at smaller sizes |
| Retrieval | Hybrid **BM25 + semantic** (reciprocal-rank fusion) · per-company **subquery decomposition** · **table-neighbor expansion** (a hit pulls in its full page ± 1) · statement **anchors** · **coverage check** with retry | Exact line items ("unearned revenue") are keyword targets embeddings miss; multi-company questions need every company's evidence present before answering |
| Prompt | `system_prompt_v3.md` | Per-company line-item vocabulary, mandatory verbatim row quoting with column checks, known-trap list (segment recast, R&D proxy, fiscal-year mismatches), calibrated abstention |
| Forecast/advice policy | Labeled scenario estimates with method + range; never investment advice | A dead-end refusal is unhelpful; an unlabeled forecast is a hallucination — this is the middle ground |

## Evaluation summary

Graded on the 10 peer-group competition questions against a human-verified
answer key (5-dimension weighted score, trap values for known wrong numbers,
calibrated abstention):

- Original baseline chatbot: ~0/10 fully correct
- Improved retrieval + prompt (this build): **98.3/100 mean, 0 misleading answers**
- Model choice mattered far less than retrieval quality: on identical context,
  three different models all scored 89+.

Known limitations: PyPDF linearizes tables (a table-aware parser is natural
future work); company detection is keyword-based; MMR can still miss figures
that appear only in exhibits far from semantically similar text.

## Team

Team 10: Chengran Song, Fei Zhang, Jenelle Ma, Kevin Wang, Yiyuan Ning, Zeyuan Wang
