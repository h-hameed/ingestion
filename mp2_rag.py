import argparse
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
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    settings = yaml.safe_load((ROOT / "Config" / "settings.yml").read_text(encoding="utf-8"))
    data_dir, golden_path, settings = select_profile(ROOT, settings, args.profile)
    client = make_client()
    qdrant = make_qdrant_client()
    if args.command == "ingest":
        count = ingest(data_dir, qdrant, client, settings)
        print(f"Saved {count} chunks to Qdrant alias {settings['qdrant_collection']}.")
    elif args.command == "validate":
        from eval.evaluate import evaluate
        evaluate(golden_path, load_chunks(qdrant, settings["qdrant_collection"], settings["embedding_model"]),
                 client, settings)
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
