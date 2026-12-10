import fitz


def parse_pdf(path):
    """Extract text from each page of a text-based PDF."""
    with fitz.open(str(path)) as document:
        return "\n\n".join(page.get_text() for page in document)
