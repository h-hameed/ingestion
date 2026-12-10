import re
from pathlib import Path

from .guardrails import BLOCKED, REFUSAL, check_question, clean_answer
from .retrieval import retrieve

ROOT = Path(__file__).resolve().parents[2]


def answer_question(question, store, client, settings):
    """Answer only using retrieved text and return its verified source labels."""
    safe_question = check_question(question)
    if safe_question is None:
        return {"answer": BLOCKED, "sources": [], "citations": [], "retrieved": []}
    results = retrieve(safe_question, store, client, settings)
    if not results:
        return {"answer": REFUSAL, "sources": [], "citations": [], "retrieved": []}
    system_prompt = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
    template = (ROOT / "prompts" / "answer.txt").read_text(encoding="utf-8")
    context = "\n\n".join(f"[{number}] Source: {item['source']}"
                           + (f" | Section: {item['section']}" if item.get("section") else "")
                           + f"\n{item['text']}"
                           for number, item in enumerate(results, start=1))
    user_prompt = template.replace("{context}", context).replace("{question}", safe_question)
    response = client.chat.completions.create(
        model=settings["chat_model"], temperature=0,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
    )
    answer = clean_answer(response.choices[0].message.content or "")
    if answer == REFUSAL:
        return {"answer": REFUSAL, "sources": [], "citations": [], "retrieved": results}
    citations = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
    if not citations or any(number < 1 or number > len(results) for number in citations):
        return {"answer": REFUSAL, "sources": [], "citations": [], "retrieved": results}
    citations = [{"number": number, "source": results[number - 1]["source"],
                  "chunk_number": results[number - 1]["chunk_number"]}
                 for number in dict.fromkeys(citations)]
    for citation in citations:
        source = results[citation["number"] - 1]
        if source.get("section"):
            citation["section"] = source["section"]
    sources = list(dict.fromkeys(item["source"] for item in citations))
    return {"answer": answer, "sources": sources, "citations": citations, "retrieved": results}
