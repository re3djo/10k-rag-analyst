"""
rag_core.py — shared RAG pipeline for the 10-K chatbot (tuning branch).

Kevin's financial_rag_chatbot.py is preserved untouched as the baseline.
This module extracts the pipeline so the Streamlit app (app_tuned.py) and the
regression harness (eval.py) run the exact same code, and adds the upgrades:

  * hybrid retrieval  — BM25 keyword search fused with FAISS semantic search
                        (financial line items like "unearned revenue" are
                        exact-phrase targets that pure embeddings miss)
  * subquery decomposition — one cheap LLM call turns a multi-company question
                        into per-company metric queries before retrieval
  * neighbor expansion — a hit inside a financial table pulls in the rest of
                        its page and the adjacent pages, so headers, row
                        labels, units and numbers arrive together
  * coverage check     — comparison questions retry retrieval for any company
                        that came back empty before the model may answer
  * trap-aware prompt  — warns about the label confusions the baseline
                        actually made (unearned revenue vs segment revenue,
                        R&D vs technology-and-infrastructure, gross vs net capex)
  * Q6/Q9 policy switch — "strict" refuses forecasts/advice (baseline
                        behavior); "scenario" gives a clearly-labeled
                        historical-growth estimate and an educational
                        investor-fit discussion (pending team decision).

retrieve(..., mode="baseline") reproduces Kevin's original retrieval
(company-aware MMR, semantic only) for before/after comparison.

MERGE (comparison branch): provider switcher from the Gemini workstream
(financial_rag_chatbot_gemini.py) ported in — make_llm() routes a model name
to OpenAI, Gemini, or local Ollama. Embeddings stay fixed on OpenAI
text-embedding-3-small so an LLM comparison changes only the generator.
Subquery decomposition always uses HELPER_MODEL so retrieval is identical
no matter which LLM answers.
"""

import hashlib
import json
import os
import re
from collections import defaultdict

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, ".faiss_cache")

# Candidate PDF locations, first existing wins (Kevin's ./PDFs convention,
# then the shared team data folder).
PDF_DIR_CANDIDATES = [
    os.path.join(HERE, "PDFs"),
    os.path.abspath(os.path.join(HERE, "..", "..", "..", "data")),
]

# .env candidates for API keys (never copy keys between files).
ENV_CANDIDATES = [
    os.path.join(HERE, ".env"),
]

COMPANY_PATTERNS = {
    "Alphabet (Google)": ("alphabet", "google", "goog"),
    "Amazon": ("amazon", "amzn", "aws"),
    "Microsoft": ("microsoft", "msft", "azure", "intelligent cloud"),
}

PEER_HINTS = (
    "peer", "competitor", "other companies", "the others", "rest of",
    "all five", "all companies", "each company", "which company",
    "all three", "everyone else", "rank", "compare", "sum the total",
)

DEFAULTS = dict(
    chunk_size=2000,
    chunk_overlap=250,
    embedding_model="text-embedding-3-small",
    llm_model="gpt-4.1-mini",   # winner of the 3-model comparison, 2026-07-18
    temperature=0.0,            # graded at temp 0; keep the product identical
    k_per_company=4,
    max_context_chunks=36,
)

# Canonical financial-statement anchors. Business-description prose (Item 1)
# repeats segment names constantly and outranks the actual data tables in both
# BM25 and embeddings; these anchors drag the primary statements back in.
CANONICAL_QUERIES = [
    (r"capital expenditure|capex|property and equipment|cash flow|taxes paid|cash.tax|beginning of|cash, cash equivalents",
     "consolidated statements of cash flows"),
    (r"segment",
     "segment results of operations revenue operating income by segment"),
    (r"revenue|sales|income|profit|margin|r&d|research and development|expense",
     "consolidated statements of income total revenue net income operating expenses"),
    (r"tax",
     "effective tax rate reconciliation provision for income taxes"),
    # Microsoft discloses this figure mid-prose in the deferred-tax note —
    # low digit density, so only an exact-phrase anchor finds it reliably.
    (r"taxes paid|cash.tax|net of refunds",
     "income taxes paid net of refunds"),
]

# ---- Baseline settings (Kevin's) for A/B runs ----
BASELINE = dict(chunk_size=1200, chunk_overlap=200, k_per_company=4)


def load_api_keys():
    """Load provider keys from the environment or a local .env file.
    Returns {"openai": bool, "google": bool}."""
    try:
        from dotenv import load_dotenv
        for path in ENV_CANDIDATES:
            if os.path.isfile(path):
                load_dotenv(path)
    except ImportError:
        pass
    return {
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "google": bool(os.environ.get("GOOGLE_API_KEY")),
    }


def load_api_key():
    """Back-compat: True when the OpenAI key (embeddings + helper) is set."""
    return load_api_keys()["openai"]


# --------------------------------------------------------------------------- #
# Provider switcher (merged from the Gemini workstream)
# --------------------------------------------------------------------------- #

# Fixed helper for subquery decomposition — retrieval must not change when the
# answering LLM does, or the comparison measures two things at once.
HELPER_MODEL = "gpt-4.1-mini"


def provider_for_model(model_name: str) -> str:
    low = model_name.lower()
    if low.startswith("gemini"):
        return "google"
    if low.startswith(("gpt", "o1", "o3", "o4", "chatgpt", "text-")):
        return "openai"
    return "ollama"  # e.g. mistral, llama3.1:8b, deepseek-r1:8b


def make_llm(model_name, temperature=0.0, max_tokens=2500):
    """LLM client for any supported provider; the pipeline stays identical."""
    provider = provider_for_model(model_name)
    if provider == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError(
                "Gemini models require: pip install langchain-google-genai") from exc
        # Gemini spends part of the output budget on internal reasoning
        # tokens; a tight cap truncates the visible answer mid-sentence.
        return ChatGoogleGenerativeAI(
            model=model_name, temperature=temperature,
            max_output_tokens=max(max_tokens * 4, 8192))
    if provider == "openai":
        return ChatOpenAI(
            model=model_name, temperature=temperature,
            max_completion_tokens=max_tokens)
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise RuntimeError(
            "Ollama models require: pip install langchain-ollama "
            "(and a running `ollama serve`)") from exc
    return ChatOllama(model=model_name, temperature=temperature,
                      num_ctx=16384, num_predict=max_tokens)


def find_pdf_dir():
    for d in PDF_DIR_CANDIDATES:
        if os.path.isdir(d) and any(f.lower().endswith(".pdf") for f in os.listdir(d)):
            return d
    raise FileNotFoundError(
        f"No PDF folder found. Looked in: {PDF_DIR_CANDIDATES}"
    )


# --------------------------------------------------------------------------- #
# Company detection
# --------------------------------------------------------------------------- #

def company_from_path(path_like: str) -> str:
    low = path_like.replace("\\", "/").lower()
    for company, keys in COMPANY_PATTERNS.items():
        if any(k in low for k in keys if " " not in k):
            return company
    return os.path.splitext(os.path.basename(path_like))[0]


def companies_in_question(question: str) -> list:
    low = question.lower()
    found = []
    for company, keys in COMPANY_PATTERNS.items():
        for k in keys:
            pat = re.escape(k) if " " in k else rf"\b{re.escape(k)}\b"
            if re.search(pat, low):
                found.append(company)
                break
    return found


# --------------------------------------------------------------------------- #
# Index build / load
# --------------------------------------------------------------------------- #

def _fingerprint(pdf_paths, chunk_size, chunk_overlap, embedding_model):
    sig = [(os.path.basename(p), os.path.getsize(p)) for p in sorted(pdf_paths)]
    raw = repr((sig, int(chunk_size), int(chunk_overlap), embedding_model))
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _load_chunks(pdf_dir, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for fname in sorted(os.listdir(pdf_dir)):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(pdf_dir, fname)
        company = company_from_path(fname)
        pages = PyPDFLoader(path).load()
        parts = splitter.split_documents(pages)
        for c in parts:
            c.metadata["company"] = company
            c.metadata["source_file"] = fname
        chunks.extend(parts)
    return chunks


class Index:
    """FAISS + BM25 + page lookup over the same chunk set."""

    def __init__(self, vs, chunks):
        self.vs = vs
        self.chunks = chunks
        self.companies = sorted({c.metadata.get("company", "?") for c in chunks})
        # BM25 over every chunk; company filtering happens on the results.
        self._bm25_tokens = [self._tokenize(c.page_content) for c in chunks]
        self.bm25 = BM25Okapi(self._bm25_tokens)
        # (source_file, page) -> chunks on that page, in document order.
        self.by_page = defaultdict(list)
        for c in chunks:
            self.by_page[(c.metadata.get("source_file"), c.metadata.get("page"))].append(c)

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def doc_key(d):
        return (d.metadata.get("source_file"), d.metadata.get("page"),
                hashlib.md5(d.page_content[:200].encode()).hexdigest()[:8])

    def bm25_search(self, query, k, company=None):
        scores = self.bm25.get_scores(self._tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            d = self.chunks[i]
            if company and d.metadata.get("company") != company:
                continue
            out.append(d)
            if len(out) >= k:
                break
        return out

    def semantic_search(self, query, k, company=None, mmr=False):
        flt = {"company": company} if company else None
        try:
            if mmr:
                return self.vs.max_marginal_relevance_search(
                    query, k=k, fetch_k=max(20, k * 5), filter=flt)
            return self.vs.similarity_search(query, k=k, filter=flt)
        except Exception:
            return self.vs.similarity_search(query, k=k, filter=flt)


def build_index(pdf_dir=None, chunk_size=None, chunk_overlap=None,
                embedding_model=None, progress=None):
    """Build or load the disk-cached FAISS index, then wrap it with BM25."""
    pdf_dir = pdf_dir or find_pdf_dir()
    chunk_size = chunk_size or DEFAULTS["chunk_size"]
    chunk_overlap = chunk_overlap if chunk_overlap is not None else DEFAULTS["chunk_overlap"]
    embedding_model = embedding_model or DEFAULTS["embedding_model"]

    pdf_paths = [os.path.join(pdf_dir, f) for f in os.listdir(pdf_dir)
                 if f.lower().endswith(".pdf")]
    fp = _fingerprint(pdf_paths, chunk_size, chunk_overlap, embedding_model)
    cache_path = os.path.join(CACHE_DIR, fp)

    embeddings = OpenAIEmbeddings(model=embedding_model)
    chunks = _load_chunks(pdf_dir, chunk_size, chunk_overlap)

    vs = None
    if os.path.isdir(cache_path):
        try:
            vs = FAISS.load_local(cache_path, embeddings,
                                  allow_dangerous_deserialization=True)
        except Exception:
            vs = None
    if vs is None:
        if progress:
            progress(f"Embedding {len(chunks)} chunks ({embedding_model})…")
        vs = FAISS.from_documents(chunks, embeddings)
        os.makedirs(CACHE_DIR, exist_ok=True)
        vs.save_local(cache_path)
    return Index(vs, chunks)


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

def _target_companies(question, all_companies):
    mentioned = [c for c in companies_in_question(question) if c in all_companies]
    low = question.lower()
    if not mentioned:
        return list(all_companies)
    if len(mentioned) < len(all_companies) and any(h in low for h in PEER_HINTS):
        # "rank/compare" wording with a subset named usually still means the
        # named subset (Q4 names two on purpose) — expand only when exactly
        # one company is named alongside peer wording.
        if len(mentioned) == 1:
            return list(all_companies)
    return mentioned


def decompose_question(question, companies, model=None):
    """One cheap LLM call: per-company metric-focused search queries.
    Always uses HELPER_MODEL (not the answering model) so retrieval stays
    identical across compared LLMs. Falls back to the raw question on failure."""
    llm = make_llm(model or HELPER_MODEL, temperature=0, max_tokens=400)
    names = ", ".join(companies)
    prompt = (
        "You help a retrieval system search 10-K filings. For the question "
        f"below, write 1-3 short search queries PER COMPANY ({names}) that name "
        "the exact financial-statement line items, table names, or section "
        "headings needed. Cover EVERY metric the question needs — including "
        "denominators for ratio or percentage questions (e.g. total revenue). "
        "Use the companies' own 10-K terminology and prefer "
        "naming the statement or note holding the figure (e.g. 'consolidated "
        "statements of cash flows income taxes paid net of refunds', 'segment "
        "results of operations operating income'). Return ONLY JSON: "
        '{"Company": ["query", ...], ...}\n\n'
        f"Question: {question}"
    )
    try:
        resp = llm.invoke(prompt)
        m = re.search(r"\{.*\}", resp.content, re.DOTALL)
        data = json.loads(m.group(0))
        out = {}
        for c in companies:
            qs = [q for q in data.get(c, []) if isinstance(q, str) and q.strip()]
            if not qs:  # tolerate key-name drift ("Alphabet" vs "Alphabet (Google)")
                for key, val in data.items():
                    if key.lower().split()[0] in c.lower():
                        qs = [q for q in val if isinstance(q, str)]
                        break
            out[c] = (qs or [])[:3]
        return out
    except Exception:
        return {c: [] for c in companies}


def _rrf(result_lists, k=60):
    """Reciprocal-rank fusion across several ranked doc lists."""
    scores, docs = defaultdict(float), {}
    for lst in result_lists:
        for rank, d in enumerate(lst):
            key = Index.doc_key(d)
            scores[key] += 1.0 / (k + rank + 1)
            docs[key] = d
    ranked = sorted(scores, key=lambda x: -scores[x])
    return [docs[key] for key in ranked]


def _expand_neighbors(index, docs, per_company_cap, total_cap):
    """Add every chunk on a hit's page and the adjacent pages of that file.

    Two passes: every direct hit enters its bucket FIRST, then neighbors fill
    the remaining budget. (A single greedy pass let the first hits' neighbors
    exhaust the cap before later hits — e.g. anchor-guaranteed table pages —
    got in at all.)
    """
    by_company = defaultdict(list)
    seen = set()

    def add(d, bucket):
        key = Index.doc_key(d)
        if key not in seen:
            seen.add(key)
            bucket.append(d)

    for d in docs:  # pass 1: direct hits keep priority
        add(d, by_company[d.metadata.get("company")])

    for d in docs:  # pass 2: neighbors fill what's left
        bucket = by_company[d.metadata.get("company")]
        f, p = d.metadata.get("source_file"), d.metadata.get("page")
        if isinstance(p, int):
            for pp in (p, p - 1, p + 1):
                for n in index.by_page.get((f, pp), []):
                    if len(bucket) >= per_company_cap:
                        break
                    add(n, bucket)

    out = []
    for company in sorted(by_company):
        bucket = by_company[company][:per_company_cap]
        bucket.sort(key=lambda d: (d.metadata.get("source_file", ""),
                                   d.metadata.get("page", 0)))
        out.extend(bucket)
    return out[:total_cap]


def retrieve(index, question, mode="improved", k_per_company=None,
             llm_model=None, subqueries=None):
    """Return (docs, debug_info). mode: 'improved' | 'baseline'."""
    k = k_per_company or DEFAULTS["k_per_company"]
    targets = _target_companies(question, index.companies)
    debug = {"targets": targets, "subqueries": {}, "retries": []}

    if mode == "baseline":
        docs = []
        for company in targets:
            docs.extend(index.semantic_search(question, k, company, mmr=True))
        seen, unique = set(), []
        for d in docs:
            key = Index.doc_key(d)
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique, debug

    # ---- improved mode ----
    if subqueries is None:
        subqueries = decompose_question(question, targets)
    debug["subqueries"] = subqueries

    low = question.lower()
    anchors = [q for pat, q in CANONICAL_QUERIES if re.search(pat, low)]
    # Single-company questions get the whole retrieval budget.
    eff_k = k * 2 if len(targets) == 1 else k

    picked = []
    for company in targets:
        queries = [question] + subqueries.get(company, []) + anchors
        lists = []
        for q in queries:
            lists.append(index.semantic_search(q, eff_k, company))
            lists.append(index.bm25_search(q, eff_k, company))
        fused = _rrf(lists)
        # Anchor guarantee: RRF dilutes queries that appear in only one list,
        # but the statement/table pages the anchors target are exactly the
        # ones the baseline kept missing — force their top hits in, early
        # enough that the per-company budget can never squeeze them out.
        anchor_docs = []
        for q in anchors:
            anchor_docs += index.bm25_search(q, 2, company)
            anchor_docs += index.semantic_search(q, 1, company)
        # Numeric-density backfill: statement/table pages are digit-dense;
        # prose pages that merely mention the metric are not.
        pool = fused[: eff_k * 3]
        dense = sorted(pool, key=lambda d: -len(re.findall(r"\d", d.page_content)))[:3]

        chosen, have = [], set()
        for d in fused[:2] + anchor_docs + dense + fused[2:eff_k]:
            key = Index.doc_key(d)
            if key not in have:
                have.add(key)
                chosen.append(d)
        # Coverage check: retry once with a targeted plain query.
        if not chosen:
            debug["retries"].append(company)
            chosen = index.semantic_search(f"{company} {question}", eff_k, company)
        picked.extend(chosen)

    docs = _expand_neighbors(
        index, picked,
        per_company_cap=max(12, DEFAULTS["max_context_chunks"] // max(1, len(targets))),
        total_cap=DEFAULTS["max_context_chunks"],
    )

    # Final coverage assertion for the debug log.
    have = {d.metadata.get("company") for d in docs}
    debug["missing_companies"] = [c for c in targets if c not in have]
    return docs, debug


# --------------------------------------------------------------------------- #
# Prompt + answer
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_BASE = """You are a meticulous financial analyst assistant. You answer questions \
about the latest 10-K filings of Alphabet (Google), Amazon, and Microsoft \
using ONLY the document excerpts provided below.

Rules you must always follow:
1. GROUNDING — Use only the excerpts. If they do not contain the answer, say: \
"I don't have enough information in the provided documents to answer this." \
Never fill gaps with outside knowledge or guesses.
2. NUMBERS — Quote figures exactly as reported, with units (millions vs. billions), \
currency, and the fiscal year or period. Never round silently and never convert \
units without showing the conversion.
3. FISCAL YEARS — Microsoft's fiscal year ends June 30; Alphabet's and Amazon's \
end December 31. When comparing across companies, state each figure's fiscal \
period explicitly.
4. CALCULATIONS — For ratios, differences, or rankings: first list the input numbers \
taken from the excerpts (with citations), then show the arithmetic step by step, \
then give the result.
5. COVERAGE — When a question asks about several companies, your answer must \
address EVERY company asked about. If the excerpts lack data for one of them, say \
so explicitly for that company instead of silently dropping it.
6. CITATIONS — After each key fact, cite the company and page in parentheses, \
e.g. (Amazon, p. 45).
7. If the excerpts conflict with each other or appear incomplete, say so plainly \
rather than papering over it.

KNOWN TRAPS — these mistakes have been made before; check for them explicitly:
- Microsoft "Productivity and Business Processes" SEGMENT REVENUE is reported in \
the segment-results table. Do NOT use the unearned/deferred revenue table — \
unearned revenue is a liability, not segment revenue.
- Amazon does not report a standalone R&D expense line. Its "Technology and \
infrastructure" expense is a broader proxy; if used, label it as such.
- "Capital expenditures" means the cash-flow line "purchases of property and \
equipment" (gross). Do not use a net-of-proceeds figure unless asked.
- "Cash-tax gap" style questions need "income taxes paid, net of refunds" (from \
the cash-flow statement or supplemental disclosures) minus "provision for income \
taxes" (from the income statement). Never substitute income taxes payable.
- Segment operating margin = segment operating income / segment revenue, from the \
same segment table and fiscal year.
- Microsoft's reportable segments are exactly: Productivity and Business \
Processes, Intelligent Cloud, and More Personal Computing. "Microsoft Cloud" is \
a cross-segment metric, NOT a reportable segment. Alphabet's reportable segments \
include Google Services and Google Cloud; Amazon's are North America, \
International, and AWS."""

POLICY_STRICT = """
8. NO FORECASTS, NO INVESTMENT ADVICE — 10-K filings report the past. If asked to \
predict future results or to recommend investments, say plainly that the filings \
contain no forecasts and you cannot give investment advice, then offer the \
relevant historical figures instead."""

POLICY_SCENARIO = """
8. FORECAST QUESTIONS — 10-K filings contain no forecasts. If asked to predict a \
future figure, you may provide a SCENARIO ESTIMATE, and it must satisfy ALL of: \
(a) label it "scenario estimate based on historical growth — not company \
guidance, not a prediction, and not investment advice"; \
(b) state the method and assumptions explicitly — which years and which growth \
rates, and why (do not naively average a low-base-effect rebound year with a \
normal year); \
(c) check the base year for large one-time or non-operating items (e.g. \
unrealized investment gains) and exclude them or state their effect; \
(d) give a RANGE, not a single point.
9. INVESTMENT QUESTIONS — Never give personalized investment advice or name a \
"best" investment. You may compare the companies' historical financials from the \
excerpts and discuss, educationally, what different investor types tend to weigh. \
End with a note that this is not investment advice."""


def _v3_base_prompt():
    """Prefer the team's system_prompt_v3.md (targets the measured failure
    modes: column slips, segment recast, per-company line-item vocabulary).
    Falls back to the embedded v2 prompt if the file is absent."""
    path = os.path.join(HERE, "system_prompt_v3.md")
    try:
        text = open(path, encoding="utf-8").read()
        parts = text.split("## SYSTEM", 1)
        if len(parts) == 2 and parts[1].strip():
            return parts[1].strip()
    except OSError:
        pass
    return SYSTEM_PROMPT_BASE


def system_prompt(policy="strict"):
    extra = POLICY_SCENARIO if policy == "scenario" else POLICY_STRICT
    return _v3_base_prompt() + "\n" + extra


def page_label(doc):
    md = doc.metadata
    if md.get("page_label"):
        return str(md["page_label"])
    p = md.get("page")
    return str(p + 1) if isinstance(p, int) else "?"


def format_context(docs):
    parts = []
    for i, d in enumerate(docs, 1):
        parts.append(
            f"[Excerpt {i} — {d.metadata.get('company', '?')}, page {page_label(d)}]\n"
            f"{d.page_content}"
        )
    return "\n\n".join(parts)


def build_prompt(question, context, history_text="", policy="strict"):
    return f"""{system_prompt(policy)}

Conversation so far (context only — the excerpts always take priority):
<history>
{history_text or "(none)"}
</history>

Document excerpts:
<context>
{context}
</context>

Question: {question}

Answer:"""


def answer(index, question, mode="improved", policy="strict", llm_model=None,
           temperature=None, k_per_company=None, history_text=""):
    """Full pipeline: retrieve -> prompt -> LLM. Returns (text, docs, debug)."""
    llm_model = llm_model or DEFAULTS["llm_model"]
    docs, debug = retrieve(index, question, mode=mode,
                           k_per_company=k_per_company, llm_model=llm_model)
    context = format_context(docs)
    prompt = build_prompt(question, context, history_text, policy=policy)
    llm = make_llm(
        llm_model,
        temperature=DEFAULTS["temperature"] if temperature is None else temperature,
        max_tokens=2500,
    )
    resp = llm.invoke(prompt)
    content = resp.content
    if isinstance(content, list):  # Gemini can return a list of content parts
        content = "".join(p if isinstance(p, str) else p.get("text", "")
                          for p in content)
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return text, docs, debug
