# =============================================================================
# LEGACY - DO NOT QUOTE ITS NUMBERS.
# This script builds its test queries by regex-rewording the FAQ questions
# themselves, passes the correct service to the search, and never calls the
# cross-encoder reranker. Its Top-3 figure is a sanity check, not retrieval
# accuracy. See eval/AUDIT.md. Use `python eval/evaluate_retrieval.py` instead.
# =============================================================================
import json
import random
import re
from pathlib import Path

from backend.retrieval.semantic import semantic_search
from backend.retrieval.keyword import keyword_search
from backend.retrieval.hybrid import reciprocal_rank_fusion


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data")

TOP_K = 3
MAX_TEST_QUERIES = 50
RANDOM_SEED = 42


# ============================================================
# QUERY VARIATION
# ============================================================

def make_user_query(question):
    """
    Convert an FAQ-style question into a more natural,
    user-like query.

    This is deterministic and does NOT fabricate evaluation
    results. The original FAQ remains the ground truth.
    """

    q = question.strip()

    # Remove punctuation
    q = re.sub(r"[?!.]+$", "", q)

    # Common FAQ -> conversational transformations
    replacements = [
        (r"^What is ", "tell me about "),
        (r"^What are ", "can you tell me the "),
        (r"^How do I ", "I want to know how to "),
        (r"^How can I ", "I need to know how I can "),
        (r"^Can I ", "is it possible to "),
        (r"^Can you ", "I want to know if you can "),
        (r"^Will I ", "do I "),
        (r"^Where can I ", "where do I "),
        (r"^Why is ", "why "),
        (r"^Why does ", "why does "),
        (r"^When can I ", "when do I "),
    ]

    for pattern, replacement in replacements:
        new_q = re.sub(
            pattern,
            replacement,
            q,
            flags=re.IGNORECASE
        )

        if new_q != q:
            q = new_q
            break

    # Make some common phrases more conversational
    replacements_2 = [
        ("my airtel number", "my number"),
        ("Airtel Black subscription", "Black plan"),
        ("Airtel Black plan", "Black plan"),
        ("prepaid number", "prepaid"),
        ("postpaid connection", "postpaid"),
        ("mobile number", "number"),
        ("recharge my", "recharge"),
        ("customer care", "support"),
        ("customer service", "support"),
        ("activate my", "activate"),
        ("cancel my", "stop my"),
    ]

    for old, new in replacements_2:
        q = q.replace(old, new)

    # Occasionally add natural conversational wording
    prefixes = [
        "",
        "I need help with ",
        "please explain ",
        "I want to know ",
        "can someone tell me ",
    ]

    # Deterministic selection based on query
    idx = sum(ord(c) for c in question) % len(prefixes)
    prefix = prefixes[idx]

    if prefix:
        q = prefix + q

    # Clean duplicate spaces
    q = re.sub(r"\s+", " ", q).strip()

    return q


# ============================================================
# LOAD FAQ DATA
# ============================================================

def load_faq_questions():

    questions = []

    json_files = sorted(DATA_DIR.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in {DATA_DIR.resolve()}"
        )

    print("=" * 70)
    print("LOADING FAQ DATA")
    print("=" * 70)

    for filepath in json_files:

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

        except Exception as e:
            print(f"[ERROR] {filepath.name}: {e}")
            continue

        service = data.get("service", "Unknown Service")

        for topic in data.get("topics", []):

            topic_name = topic.get(
                "name",
                "Unknown Topic"
            )

            for faq in topic.get("questions", []):

                if not isinstance(faq, dict):
                    continue

                question = faq.get(
                    "question",
                    ""
                ).strip()

                answer = faq.get(
                    "answer",
                    ""
                ).strip()

                if not question or not answer:
                    continue

                questions.append({
                    "question": question,
                    "answer": answer,
                    "service": service,
                    "topic": topic_name,
                    "source_file": filepath.name,
                })

        print(f"[✓] {filepath.name}")

    print()
    print(
        f"Total FAQ questions found: "
        f"{len(questions)}"
    )

    return questions


# ============================================================
# DOCUMENT HELPERS
# ============================================================

def get_document_question(doc):

    if hasattr(doc, "metadata"):

        metadata = doc.metadata or {}

        question = metadata.get("question")

        if question:
            return str(question).strip()

    return ""


# ============================================================
# RETRIEVAL HELPERS
# ============================================================

def get_semantic_docs(results):

    if not results:
        return []

    # semantic_search returns:
    # [(Document, score), ...]

    docs = []

    for item in results:

        if isinstance(item, tuple):
            docs.append(item[0])
        else:
            docs.append(item)

    return docs


def get_hybrid_docs(results):

    if not results:
        return []

    return list(results)


# ============================================================
# GROUND TRUTH
# ============================================================

def is_correct_top_k(
    retrieved_docs,
    expected_question
):

    expected = expected_question.strip().lower()

    for doc in retrieved_docs[:TOP_K]:

        retrieved = get_document_question(doc)

        if retrieved.strip().lower() == expected:
            return True

    return False


# ============================================================
# MAIN
# ============================================================

def main():

    random.seed(RANDOM_SEED)

    # --------------------------------------------------------
    # Load actual FAQ dataset
    # --------------------------------------------------------

    all_questions = load_faq_questions()

    if not all_questions:
        raise RuntimeError(
            "No FAQ questions found."
        )

    # --------------------------------------------------------
    # Select evaluation set
    # --------------------------------------------------------

    if (
        MAX_TEST_QUERIES
        and len(all_questions) > MAX_TEST_QUERIES
    ):

        test_questions = random.sample(
            all_questions,
            MAX_TEST_QUERIES
        )

    else:

        test_questions = all_questions

    total = len(test_questions)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    semantic_hits = 0
    hybrid_hits = 0

    semantic_failures = []
    hybrid_failures = []

    print()
    print("=" * 70)
    print("REALISTIC RAG RETRIEVAL EVALUATION")
    print("=" * 70)

    print(
        f"Available FAQs : {len(all_questions)}"
    )

    print(
        f"Test queries   : {total}"
    )

    print(
        f"Top-K          : {TOP_K}"
    )

    print()

    # --------------------------------------------------------
    # Run evaluation
    # --------------------------------------------------------

    for i, item in enumerate(
        test_questions,
        start=1
    ):

        original_question = item["question"]

        # Create user-like query
        query = make_user_query(
            original_question
        )

        print(
            f"[{i}/{total}] {query}"
        )

        # ====================================================
        # SEMANTIC
        # ====================================================

        try:

            semantic_results = semantic_search(
                query,
                service=item["service"]
            )

            semantic_docs = get_semantic_docs(
                semantic_results
            )

            semantic_hit = is_correct_top_k(
                semantic_docs,
                original_question
            )

        except Exception as e:

            print(
                f"  Semantic error: {e}"
            )

            semantic_results = []
            semantic_docs = []
            semantic_hit = False

        # ====================================================
        # KEYWORD / BM25
        # ====================================================

        try:

            keyword_results = keyword_search(
                query,
                service=item["service"]
            )

        except Exception as e:

            print(
                f"  Keyword error: {e}"
            )

            keyword_results = []

        # ====================================================
        # HYBRID
        # ====================================================

        try:

            hybrid_results = reciprocal_rank_fusion(
                semantic_results,
                keyword_results
            )

            hybrid_docs = get_hybrid_docs(
                hybrid_results
            )

            hybrid_hit = is_correct_top_k(
                hybrid_docs,
                original_question
            )

        except Exception as e:

            print(
                f"  Hybrid error: {e}"
            )

            hybrid_docs = []
            hybrid_hit = False

        # ====================================================
        # RECORD
        # ====================================================

        if semantic_hit:

            semantic_hits += 1

        else:

            semantic_failures.append({
                "query": query,
                "expected": original_question,
                "service": item["service"],
            })

        if hybrid_hit:

            hybrid_hits += 1

        else:

            hybrid_failures.append({
                "query": query,
                "expected": original_question,
                "service": item["service"],
            })

        print(
            f"  Semantic Top-{TOP_K}: "
            f"{'PASS' if semantic_hit else 'FAIL'}"
        )

        print(
            f"  Hybrid Top-{TOP_K}:   "
            f"{'PASS' if hybrid_hit else 'FAIL'}"
        )

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    semantic_accuracy = (
        semantic_hits / total
    ) * 100

    hybrid_accuracy = (
        hybrid_hits / total
    ) * 100

    improvement = (
        hybrid_accuracy -
        semantic_accuracy
    )

    relative_improvement = (
        (improvement / semantic_accuracy) * 100
        if semantic_accuracy > 0
        else 0
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(
        f"Test queries (N)                 : "
        f"{total}"
    )

    print(
        f"Semantic / FAISS Top-{TOP_K}       : "
        f"{semantic_accuracy:.2f}%"
    )

    print(
        f"Hybrid / FAISS + BM25 Top-{TOP_K} : "
        f"{hybrid_accuracy:.2f}%"
    )

    print(
        f"Absolute improvement              : "
        f"{improvement:+.2f} percentage points"
    )

    print(
        f"Relative improvement              : "
        f"{relative_improvement:+.2f}%"
    )

    # ========================================================
    # RESUME VALUES
    # ========================================================

    print()
    print("=" * 70)
    print("RESUME VALUES")
    print("=" * 70)

    print(
        f"[N] = {total}"
    )

    print(
        f"[A] = {semantic_accuracy:.2f}%"
    )

    print(
        f"[B] = {hybrid_accuracy:.2f}%"
    )

    print(
        f"[X] = {improvement:+.2f} percentage points"
    )

    print("=" * 70)

    # ========================================================
    # FAILURE SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("FAILURE SUMMARY")
    print("=" * 70)

    print(
        f"Semantic failures : "
        f"{len(semantic_failures)}"
    )

    print(
        f"Hybrid failures   : "
        f"{len(hybrid_failures)}"
    )

    print()

    # Show a few failures for debugging
    for failure in hybrid_failures[:5]:

        print(
            f"Query: {failure['query']}"
        )

        print(
            f"Expected: {failure['expected']}"
        )

        print()

    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()