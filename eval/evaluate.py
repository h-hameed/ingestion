import json
import time
from pathlib import Path

from src.ingestion.answer import answer_question
from src.ingestion.guardrails import REFUSAL
from src.ingestion.pii import detect_pii


def retrieval_metrics(results, expected_sources):
    """Source-level hit, recall, precision and reciprocal rank."""
    ranked = list(dict.fromkeys(result["source"] for result in results))
    expected = set(expected_sources)
    relevant = [source in expected for source in ranked]
    hit = int(any(relevant))
    recall = len(set(ranked) & expected) / len(expected) if expected else 0
    precision = sum(relevant) / len(ranked) if ranked else 0
    first = next((index for index, value in enumerate(relevant, 1) if value), None)
    return hit, recall, precision, 1 / first if first else 0


def pii_metrics():
    """A tiny labeled regex smoke test; not a production privacy audit."""
    cases = [
        ("Email learner@example.com", {"EMAIL"}),
        ("SSN 123-45-6789", {"SSN"}),
        ("Call 555-123-4567", {"PHONE"}),
        ("No personal data here.", set()),
    ]
    tp = fp = fn = 0
    for text, expected in cases:
        found = {item["type"] for item in detect_pii(text)}
        tp += len(found & expected)
        fp += len(found - expected)
        fn += len(expected - found)
    return tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0


def evaluate(path, store, client, settings):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("The golden set is empty.")
    totals = [0.0, 0.0, 0.0, 0.0]
    answerable = term_pass = citation_pass = 0
    refusal_total = refusal_pass = 0
    started = time.perf_counter()
    for case in cases:
        result = answer_question(case["question"], store, client, settings)
        expected = case["expected_sources"]
        if expected:
            metrics = retrieval_metrics(result["retrieved"], expected)
            totals = [a + b for a, b in zip(totals, metrics)]
            answerable += 1
            terms_ok = all(term.lower() in result["answer"].lower() for term in case["expected_terms"])
            cited_ok = bool(set(result["sources"]) & set(expected))
            term_pass += terms_ok
            citation_pass += cited_ok
            status = f"source hit={metrics[0]}, terms={terms_ok}, expected citation={cited_ok}"
            if case.get("expected_facts"):
                fact_hits = sum(fact.lower() in result["answer"].lower()
                                for fact in case["expected_facts"])
                status += f", literal facts={fact_hits}/{len(case['expected_facts'])}"
        else:
            refusal_total += 1
            refused = result["answer"] == REFUSAL
            refusal_pass += refused
            status = f"refused={refused}"
        cited = ", ".join(f"[{item['number']}] {item['source']}"
                          + (f" — {item['section']}" if item.get("section") else "")
                          + f" (chunk {item['chunk_number']})"
                          for item in result["citations"]) or "none"
        label = f"{case['id']}: " if case.get("id") else ""
        print(f"\n{label}Q: {case['question']}\nA: {result['answer']}\nSources: {cited}\n{status}")
    if answerable:
        labels = ["Hit@K", "Source Recall@K", "Source Precision@K", "MRR@K"]
        print("\n" + " | ".join(f"{label}: {value / answerable:.2f}"
                               for label, value in zip(labels, totals)))
        print(f"Expected terms: {term_pass}/{answerable} | Expected source cited: {citation_pass}/{answerable}")
    if refusal_total:
        print(f"Out-of-scope refusals: {refusal_pass}/{refusal_total}")
    precision, recall = pii_metrics()
    print(f"PII smoke-test precision: {precision:.2f}, recall: {recall:.2f}")
    print(f"Average end-to-end time: {(time.perf_counter() - started) / len(cases):.2f}s")