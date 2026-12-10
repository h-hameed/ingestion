import argparse
import contextlib
import io
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.ingestion.answer import answer_question
from src.ingestion.embedding import make_client
from src.ingestion.pipeline import ingest
from src.ingestion.vectorstore.qdrant import load_chunks, make_qdrant_client

ROOT = Path(__file__).resolve().parent


def select_profile(root, settings, profile):
    """Choose the document folder, golden set and Qdrant alias."""
    settings = settings.copy()
    if settings.get("mp2_qdrant_collection") == settings.get("qdrant_collection"):
        raise ValueError("MP2 and documents profiles must use different Qdrant aliases.")
    if profile == "mp2":
        settings["qdrant_collection"] = settings["mp2_qdrant_collection"]
        settings["story_sections"] = True
        return root / "Data" / "mp2_corpus", root / "eval" / "mp2_goldenset.json", settings
    if profile == "documents":
        return root / "Data", root / "eval" / "goldenset.json", settings
    raise ValueError(f"Unknown profile: {profile}")


def main():
    parser = argparse.ArgumentParser(description="A small Week 7-9 RAG project")
    parser.add_argument("command", choices=["ingest", "ask", "validate"])
    parser.add_argument("question", nargs="?", help="Question for the ask command")
    parser.add_argument("--profile", choices=["documents", "mp2"], default="documents",
                        help="Use your documents (default) or the learner MP2 stories")
    parser.add_argument("--save", action="store_true",
                        help="Save MP2 validation output and five Q&A pairs (overwrites previous files)")
    args = parser.parse_args()
    if args.save and (args.command != "validate" or args.profile != "mp2"):
        parser.error("--save is only available for validate --profile mp2")
    load_dotenv(ROOT / ".env")
    settings = yaml.safe_load((ROOT / "Config" / "settings.yml").read_text(encoding="utf-8"))
    data_dir, golden_path, settings = select_profile(ROOT, settings, args.profile)
    if args.command == "validate":
        from eval.evaluate import evaluate, load_cases
        learner_path = ROOT / "data" / "learner_questions.jsonl" if args.profile == "mp2" else None
        cases = load_cases(golden_path, learner_path)
    client = make_client()
    qdrant = make_qdrant_client()
    if args.command == "ingest":
        count = ingest(data_dir, qdrant, client, settings)
        print(f"Saved {count} chunks to Qdrant alias {settings['qdrant_collection']}.")
    elif args.command == "validate":
        store = load_chunks(qdrant, settings["qdrant_collection"], settings["embedding_model"])
        if args.save:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                answers = evaluate(golden_path, store, client, settings, cases=cases)
            text = output.getvalue()
            print(text, end="")
            (ROOT / "mp2_validation.txt").write_text(text, encoding="utf-8")
            (ROOT / "mp2_qa_results.md").write_text(format_answers(answers), encoding="utf-8")
            print("Saved validation: mp2_validation.txt")
            print("Saved Q&A: mp2_qa_results.md")
        else:
            evaluate(golden_path, store, client, settings, cases=cases)
    else:
        store = load_chunks(qdrant, settings["qdrant_collection"], settings["embedding_model"])
        if args.question:
            show_answer(args.question, store, client, settings)
        else:
            print("Ask a question (or type quit).")
            while True:
                question = input("> ").strip()
                if question.lower() in {"quit", "exit"}:
                    break
                show_answer(question, store, client, settings)


def format_answers(answers):
    lines = ["# MP2 validation: questions and answers", "",
             "Actual answers and citations from the same validation run; review them before submission.", ""]
    for item in answers:
        lines.extend([f"## {item['id']}", "", f"**Question:** {item['question']}", "",
                      f"**Answer:** {item['answer']}", "", "**Citations:**"])
        if item["citations"]:
            for citation in item["citations"]:
                section = f" — {citation['section']}" if citation.get("section") else ""
                lines.append(f"- [{citation['number']}] {citation['source']}{section} "
                             f"(chunk {citation['chunk_number']})")
        else:
            lines.append("- None")
        lines.append("")
    return "\n".join(lines)


def show_answer(question, store, client, settings):
    result = answer_question(question, store, client, settings)
    print(result["answer"])
    for citation in result["citations"]:
        section = f" — {citation['section']}" if citation.get("section") else ""
        print(f"[{citation['number']}] {citation['source']}{section} (chunk {citation['chunk_number']})")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
