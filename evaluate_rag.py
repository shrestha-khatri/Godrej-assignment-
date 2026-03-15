"""
evaluate_rag.py — Step 2 of the RAG pipeline
 features:
Query rewriting: LLM rewrites each question into retrieval-optimised form
Latency tracking: ms per query for embed+retrieve+generate
LLM-as-judge: reads chunks and scores answers (no hardcoded keywords)
Expected answers: ground truth from actual GCPL documents

Queries are spread across all 3 source documents:
GCPL Annual & Integrated Report 2024-25         (q01, q02, q03, q04)
Q3 FY2026 Performance Update (Jan 23, 2026)     (q05, q06, q07)
Q2 FY2026 Performance Update (Oct 31, 2025)     (q08, q09, q10)

"""

import json
import re
import time
from dataclasses import dataclass

import chromadb
import ollama
from tabulate import tabulate

from config import (
    CHROMA_PATH,
    COLLECTION_A, COLLECTION_B,
    EMBED_MODEL_A, EMBED_MODEL_B,
    LLM_MODEL, TOP_K,
)


# Test queries

TEST_QUERIES = [

    
    {
        "id": "q01",
        "source_doc": "Q3 FY2026 Performance Update",
        "question": "What was GCPL's consolidated revenue growth and EBITDA growth in Q3 FY2026?",
        "expected_answer": (
            "GCPL delivered 9% consolidated reported revenue growth and 16% consolidated "
            "reported EBITDA growth in Q3 FY2026. Standalone organic underlying volume "
            "growth was also 9%."
        ),
    },
    {
        "id": "q02",
        "source_doc": "Annual Report 2024-25",
        "question": "What is GCPL's stated purpose and overall business strategy?",
        "expected_answer": (
            "GCPL's purpose is bringing the goodness of health and beauty to consumers "
            "in emerging markets. Its strategy is to lead through category development, "
            "funded by simplification."
        ),
    },
    {
        "id": "q03",
        "source_doc": "Q2 FY2026 Performance Update",
        "question": "What was the impact of GST changes on GCPL's business in Q2 FY2026?",
        "expected_answer": (
            "GST was reduced from 18% to 5% on personal wash and related categories. "
            "GCPL passed on the benefits effective September 22, 2025. This caused "
            "short-term disruption as distributors liquidated old inventory, impacting "
            "Q2 FY2026 performance. Consolidated revenue grew only 4% and EBITDA "
            "declined 3% due to this transition."
        ),
    },
    {
        "id": "q04",
        "source_doc": "Annual Report 2024-25",
        "question": "What were GCPL's total revenues and market capitalisation in FY2024-25?",
        "expected_answer": (
            "GCPL reported revenue of USD 1.7 billion and a market capitalisation of "
            "USD 14 billion in FY2024-25, serving over 1.4 billion consumers across "
            "80+ countries."
        ),
    },
    {
        "id": "q05",
        "source_doc": "Q2 FY2026 Performance Update",
        "question": "What new product did GCPL launch in Home Care in Q2 FY2026 and what is the category size?",
        "expected_answer": (
            "GCPL launched Godrej Spic Toilet Cleaner in October 2025 in select states "
            "of South India, priced at INR 79 for 500ml. The toilet cleaners category "
            "in India is approximately Rs 3,000 crore, growing at strong double digits."
        ),
    },
    {
        "id": "q06",
        "source_doc": "Q3 FY2026 Performance Update",
        "question": "How did Africa, USA and Middle East perform in Q3 FY2026?",
        "expected_answer": (
            "Africa, USA and Middle East delivered 19% topline growth and 18% EBITDA "
            "growth in Q3 FY2026, driven by strong performance in Hair Fashion and "
            "scale-up of Air Fresheners (Aer Pocket) across markets."
        ),
    },
    {
        "id": "q07",
        "source_doc": "Annual Report 2024-25",
        "question": "What are GCPL's four key operating measures?",
        "expected_answer": (
            "GCPL's four operating measures are: (1) industry-beating underlying volume "
            "growth, (2) more spends on brands and less on cost to serve, (3) more "
            "automation and less working capital, (4) more diversity and less "
            "environmental impact."
        ),
    },
    {
        "id": "q08",
        "source_doc": "Q2 FY2026 Performance Update",
        "question": "What was Muuchstac's revenue and market position at the time of GCPL's acquisition?",
        "expected_answer": (
            "Muuchstac had TTM revenue of approximately INR 80 crore (Sep 2025) and "
            "INR 60 crore in FY25. It held the #2 position in online men's facewash "
            "and #3 overall in men's facewash. EBITDA (adjusted) was approximately "
            "INR 30 crore. GCPL completed the acquisition on November 10, 2025."
        ),
    },
    {
        "id": "q09",
        "source_doc": "Q3 FY2026 Performance Update",
        "question": "What was GCPL's promoter and institutional shareholding pattern as of December 2025?",
        "expected_answer": (
            "As of December 31, 2025, promoters held 53.0% of GCPL. FII held 14.9%, "
            "DII held 16.4%, and others held 15.6%. Key institutional holders include "
            "BlackRock, LIC, HDFC, Vanguard, and Aditya Birla Sun Life MF."
        ),
    },
    {
        "id": "q10",
        "source_doc": "Annual Report 2024-25",
        "question": "What is GCPL's operating philosophy?",
        "expected_answer": (
            "GCPL's five operating philosophy principles are: (1) Less is more, much "
            "less is much more, (2) Consumer first, Business second, (3) Think local, "
            "Act global, (4) Tomorrow before today, (5) People and planet alongside profit."
        ),
    },
]


# Data structure 

@dataclass
class QueryResult:
    query_id:            str
    question:            str
    source_doc:          str
    expected_answer:     str
    rewritten_query:     str
    chunks:              list
    relevance_flags:     list
    precision_at_k:      float
    reciprocal_rank:     float
    generated_answer:    str
    faithfulness_score:  int
    relevance_score:     int
    judge_reasoning:     str
    latency_ms:          float


#LLM helpers 

def call_llm(prompt: str) -> str:
    return ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )["message"]["content"].strip()


def rewrite_query(question: str) -> str:
    """Rewrite question into keyword-rich retrieval query."""
    prompt = f"""You are helping a RAG system retrieve documents more effectively.

Rewrite the following question as a short, keyword-rich search query optimised
for vector similarity search over GCPL financial and business documents.
Remove question words. Keep domain-specific terms, numbers, and acronyms.
Reply with ONLY the rewritten query — no explanation, no punctuation at end.

Question: {question}

Rewritten query:"""
    rewritten = call_llm(prompt)
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten


def judge_chunk_relevance(question: str, chunk: str) -> bool:
    prompt = f"""You are evaluating a RAG retrieval system.

Question: {question}

Retrieved chunk:
\"\"\"{chunk[:800]}\"\"\"

Does this chunk contain information that directly helps answer the question?
Reply with ONLY valid JSON:
{{"relevant": true}}
or
{{"relevant": false}}
"""
    raw = call_llm(prompt)
    try:
        return bool(json.loads(raw).get("relevant", False))
    except (json.JSONDecodeError, AttributeError):
        return '"relevant": true' in raw or "relevant: true" in raw.lower()


def generate_answer(question: str, chunks: list) -> str:
    context = "\n\n---\n\n".join(chunks)
    prompt = f"""You are a financial analyst answering questions about \
Godrej Consumer Products Limited (GCPL).

Use ONLY the context provided below. Do not use any outside knowledge.
If the answer cannot be found in the context, say exactly: "Not found in context."

Context:
{context}

Question: {question}

Answer (be concise and specific):"""
    return call_llm(prompt)


def judge_answer_quality(question: str, answer: str, chunks: list) -> dict:
    context = "\n\n---\n\n".join(chunks)
    prompt = f"""You are evaluating the quality of a RAG system's answer.

Question: {question}

Retrieved context (source of truth):
\"\"\"{context[:1500]}\"\"\"

Generated answer:
\"\"\"{answer}\"\"\"

Score on two dimensions:
1. Faithfulness (1-5): Are all claims supported by the context?
   1=hallucinated  5=fully grounded in context
2. Relevance (1-5): Does it answer the question?
   1=off-topic  5=complete direct answer

Reply with ONLY valid JSON:
{{
  "faithfulness": <integer 1-5>,
  "relevance": <integer 1-5>,
  "reasoning": "<one sentence>"
}}
"""
    raw = call_llm(prompt)
    try:
        clean = re.sub(r"```json|```", "", raw).strip()
        data  = json.loads(clean)
        return {
            "faithfulness": int(data.get("faithfulness", 3)),
            "relevance":    int(data.get("relevance", 3)),
            "reasoning":    str(data.get("reasoning", "")),
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"faithfulness": 0, "relevance": 0, "reasoning": "JSON parse error"}


# Metrics 

def calc_precision(flags: list) -> float:
    return round(sum(flags) / len(flags), 3) if flags else 0.0

def calc_rr(flags: list) -> float:
    for i, flag in enumerate(flags):
        if flag:
            return round(1.0 / (i + 1), 3)
    return 0.0

def col_mean(attr: str, results: list) -> float:
    return round(sum(getattr(r, attr) for r in results) / len(results), 3)


# Core RAG pipeline 

def run_single_query(question: str, collection, embed_model: str) -> tuple:
    t_start = time.time()
    rewritten = rewrite_query(question)
    query_vec = ollama.embeddings(model=embed_model, prompt=rewritten)["embedding"]
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=TOP_K,
        include=["documents"],
    )
    chunks = result["documents"][0]
    flags  = [judge_chunk_relevance(question, chunk) for chunk in chunks]
    answer = generate_answer(question, chunks)
    latency_ms = round((time.time() - t_start) * 1000)
    quality = judge_answer_quality(question, answer, chunks)
    return rewritten, chunks, flags, answer, quality, latency_ms


def evaluate_collection(collection, embed_model: str, queries: list) -> list:
    results = []
    for q in queries:
        print(f"\n  [{q['id']}] [{q['source_doc']}]")
        print(f"         {q['question'][:65]}...")

        rewritten, chunks, flags, answer, quality, latency_ms = run_single_query(
            q["question"], collection, embed_model
        )

        print(f"         Rewritten : {rewritten[:65]}")
        print(f"         Relevant  : {sum(flags)}/{TOP_K}  {flags}")
        print(f"         Latency   : {latency_ms}ms")
        print(f"         Faith={quality['faithfulness']}/5  Relev={quality['relevance']}/5")

        results.append(QueryResult(
            query_id=q["id"],
            question=q["question"],
            source_doc=q["source_doc"],
            expected_answer=q["expected_answer"],
            rewritten_query=rewritten,
            chunks=chunks,
            relevance_flags=flags,
            precision_at_k=calc_precision(flags),
            reciprocal_rank=calc_rr(flags),
            generated_answer=answer,
            faithfulness_score=quality["faithfulness"],
            relevance_score=quality["relevance"],
            judge_reasoning=quality["reasoning"],
            latency_ms=latency_ms,
        ))
    return results


# Reporting 

def print_rewrite_table(results: list):
    rows = [[r.query_id, r.source_doc[:25], r.rewritten_query[:50]] for r in results]
    print("\n" + "="*80)
    print("QUERY REWRITING  —  LLM-rewritten queries used for embedding")
    print("="*80)
    print(tabulate(rows,
        headers=["ID", "Source doc", "Rewritten query"],
        tablefmt="rounded_outline",
    ))


def print_retrieval_table(ra: list, rb: list):
    rows = []
    for a, b in zip(ra, rb):
        rows.append([
            a.query_id,
            a.source_doc[:18],
            f"{a.precision_at_k:.2f}", f"{b.precision_at_k:.2f}",
            f"{a.reciprocal_rank:.2f}", f"{b.reciprocal_rank:.2f}",
            f"{a.latency_ms}ms",        f"{b.latency_ms}ms",
            "A" if a.reciprocal_rank >= b.reciprocal_rank else "B",
        ])
    rows.append([
        "MEAN", "",
        str(col_mean("precision_at_k",  ra)), str(col_mean("precision_at_k",  rb)),
        str(col_mean("reciprocal_rank", ra)), str(col_mean("reciprocal_rank", rb)),
        f"{col_mean('latency_ms', ra)}ms",    f"{col_mean('latency_ms', rb)}ms",
        "A" if col_mean("reciprocal_rank", ra) >= col_mean("reciprocal_rank", rb) else "B",
    ])
    print("\n" + "="*80)
    print(f"RETRIEVAL  —  {EMBED_MODEL_A}  vs  {EMBED_MODEL_B}")
    print("="*80)
    print(tabulate(rows,
        headers=["ID", "Source", "P@3(A)", "P@3(B)", "RR(A)", "RR(B)",
                 "Lat(A)", "Lat(B)", "Winner"],
        tablefmt="rounded_outline",
    ))


def print_quality_table(ra: list, rb: list):
    rows = []
    for a, b in zip(ra, rb):
        rows.append([
            a.query_id,
            a.source_doc[:18],
            f"{a.faithfulness_score}/5", f"{b.faithfulness_score}/5",
            f"{a.relevance_score}/5",    f"{b.relevance_score}/5",
        ])
    rows.append([
        "MEAN", "",
        str(col_mean("faithfulness_score", ra)),
        str(col_mean("faithfulness_score", rb)),
        str(col_mean("relevance_score",    ra)),
        str(col_mean("relevance_score",    rb)),
    ])
    print("\n" + "="*80)
    print("ANSWER QUALITY  —  LLM-as-judge  (1=bad  5=perfect)")
    print(f"  A = {EMBED_MODEL_A}   B = {EMBED_MODEL_B}")
    print("="*80)
    print(tabulate(rows,
        headers=["ID", "Source", "Faith(A)", "Faith(B)", "Relev(A)", "Relev(B)"],
        tablefmt="rounded_outline",
    ))


def print_detailed_answers(results: list, label: str):
    print(f"\n{'='*80}")
    print(f"DETAILED ANSWERS — {label}")
    print("="*80)
    for r in results:
        print(f"\n[{r.query_id}] [{r.source_doc}]")
        print(f"  Question  : {r.question}")
        print(f"  Expected  : {r.expected_answer[:200]}")
        print(f"  Generated : {r.generated_answer[:300]}")
        print(f"  Scores    : Faith={r.faithfulness_score}/5  "
              f"Relevance={r.relevance_score}/5  Latency={r.latency_ms}ms")
        print(f"  Reasoning : {r.judge_reasoning}")
        print(f"  Chunks    : {r.relevance_flags}  "
              f"({sum(r.relevance_flags)}/{TOP_K} relevant)")


def print_final_summary(ra: list, rb: list):
    mrr_a  = col_mean("reciprocal_rank", ra)
    mrr_b  = col_mean("reciprocal_rank", rb)
    lat_a  = col_mean("latency_ms", ra)
    lat_b  = col_mean("latency_ms", rb)
    winner = EMBED_MODEL_A if mrr_a >= mrr_b else EMBED_MODEL_B
    faster = EMBED_MODEL_A if lat_a <= lat_b else EMBED_MODEL_B

    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(tabulate([
        [EMBED_MODEL_A,
         col_mean("precision_at_k",     ra),
         col_mean("reciprocal_rank",    ra),
         col_mean("faithfulness_score", ra),
         col_mean("relevance_score",    ra),
         f"{lat_a}ms"],
        [EMBED_MODEL_B,
         col_mean("precision_at_k",     rb),
         col_mean("reciprocal_rank",    rb),
         col_mean("faithfulness_score", rb),
         col_mean("relevance_score",    rb),
         f"{lat_b}ms"],
    ],
    headers=["Model", "P@3", "MRR", "Faithfulness", "Relevance", "Avg Latency"],
    tablefmt="rounded_outline",
    ))
    print(f"\n  Winner by MRR    : {winner}")
    print(f"  Faster model     : {faster}")
    print(f"  Latency diff     : {abs(lat_a - lat_b):.0f}ms\n")

    # Per-document breakdown
    docs = list(dict.fromkeys(r.source_doc for r in ra))
    print("  Per-document MRR breakdown:")
    for doc in docs:
        ra_doc = [r for r in ra if r.source_doc == doc]
        rb_doc = [r for r in rb if r.source_doc == doc]
        mrr_a_doc = round(sum(r.reciprocal_rank for r in ra_doc) / len(ra_doc), 3)
        mrr_b_doc = round(sum(r.reciprocal_rank for r in rb_doc) / len(rb_doc), 3)
        winner_doc = "A" if mrr_a_doc >= mrr_b_doc else "B"
        print(f"    {doc[:30]:30s}  A={mrr_a_doc:.3f}  B={mrr_b_doc:.3f}  winner={winner_doc}")


# Main

def main():
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        col_a = client.get_collection(COLLECTION_A)
        col_b = client.get_collection(COLLECTION_B)
    except Exception:
        print("\nERROR: Collections not found in ChromaDB.")
        print("Run  python ingest.py  first, then re-run this script.\n")
        return

    print("="*80)
    print("RAG EVALUATION — GCPL Documents")
    print("="*80)
    print(f"  Model A  : {EMBED_MODEL_A}  ({col_a.count()} chunks)")
    print(f"  Model B  : {EMBED_MODEL_B}  ({col_b.count()} chunks)")
    print(f"  LLM      : {LLM_MODEL}")
    print(f"  Queries  : {len(TEST_QUERIES)}   Top-K : {TOP_K}")
    print(f"  Sources  : Annual Report 2024-25, Q3 FY26, Q2 FY26")
    print(f"  Bonuses  : query rewriting + latency tracking")

    print(f"\n--- Evaluating Model A: {EMBED_MODEL_A} ---")
    results_a = evaluate_collection(col_a, EMBED_MODEL_A, TEST_QUERIES)

    print(f"\n--- Evaluating Model B: {EMBED_MODEL_B} ---")
    results_b = evaluate_collection(col_b, EMBED_MODEL_B, TEST_QUERIES)

    print_rewrite_table(results_a)
    print_retrieval_table(results_a, results_b)
    print_quality_table(results_a, results_b)
    print_detailed_answers(results_a, EMBED_MODEL_A)
    print_detailed_answers(results_b, EMBED_MODEL_B)
    print_final_summary(results_a, results_b)


if __name__ == "__main__":
    main()