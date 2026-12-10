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


def load_cases(path, learner_path=None):
    """Load a golden set and, for MP2, the three learner question entries."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if learner_path is not None:
        if len(cases) != 2:
            raise ValueError("The MP2 golden set must contain exactly two predefined questions.")
        learner_path = Path(learner_path)
        if not learner_path.is_file():
            raise FileNotFoundError(
                f"Missing {learner_path}. On Vocareum, follow the data-folder setup in Vocareum-Guide.md."
            )
        learners = []
        for line_number, line in enumerate(learner_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{learner_path} line {line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(entry, dict):
                raise ValueError(f"{learner_path} line {line_number}: expected a JSON object.")
            for name in ("id", "question", "expected_source"):
                if not isinstance(entry.get(name), str) or not entry[name].strip():
                    raise ValueError(f"{learner_path} line {line_number}: {name} must be a non-empty string.")
            facts = entry.get("expected_facts")
            if not isinstance(facts, list) or not facts or any(
                not isinstance(fact, str) or not fact.strip() for fact in facts
            ):
                raise ValueError(f"{learner_path} line {line_number}: expected_facts must be a non-empty list of strings.")
            learners.append({
                "id": entry["id"], "question": entry["question"],
                "expected_sources": [entry["expected_source"]],
                "expected_terms": facts, "expected_facts": facts,
                "origin": "learner question (review draft status in JSONL)",
            })
        if len(learners) != 3:
            raise ValueError(f"{learner_path} must contain exactly three learner questions.")
        cases = cases + learners
        ids = [case["id"] for case in cases]
        if len(set(ids)) != len(ids):
            raise ValueError("MP2 question IDs must be unique.")
    if not cases:
        raise ValueError("The golden set is empty.")
    return cases


def evaluate(path, store, client, settings, learner_path=None, cases=None):
    if cases is None:
        cases = load_cases(path, learner_path)
    totals = [0.0, 0.0, 0.0, 0.0]
    answerable = term_pass = citation_pass = 0
    refusal_total = refusal_pass = 0
    answers = []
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
        answers.append({"id": case.get("id", ""), "question": case["question"],
                        "answer": result["answer"], "citations": result["citations"]})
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
    return answers