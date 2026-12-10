from pathlib import Path

from .Parse_docx import parse_docx
from .Parse_html import parse_html
from .Parse_pdf import parse_pdf


def parse_document(path):
    """Return text and source metadata for a supported document."""
    path = Path(path)
    parsers = {".pdf": parse_pdf, ".docx": parse_docx, ".html": parse_html,
               ".htm": parse_html}
    if path.suffix.lower() in (".md", ".txt"):
        text = path.read_text(encoding="utf-8")
    elif path.suffix.lower() in parsers:
        text = parsers[path.suffix.lower()](path)
    else:
        raise ValueError(f"Unsupported document type: {path.name}")
    return {"text": text, "doc_type": path.suffix.lower().lstrip("."), "source": path.name}
