from .recursive_chunker import chunk_recursive


def chunk_story(text, target=500, max_size=800):
    """Keep the supplied story's short standalone headings with their chunks."""
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        return []
    title = paragraphs[0].splitlines()[0].strip()
    section = title
    content = []
    pieces = []

    def add_section():
        for chunk in chunk_recursive("\n\n".join(content), target, max_size):
            pieces.append({"text": chunk, "title": title, "section": section})

    for paragraph in paragraphs[1:]:
        heading = ("\n" not in paragraph and len(paragraph) <= 100
                   and not paragraph.endswith((".", "!", "?", ":", ";")))
        if heading:
            add_section()
            section = paragraph
            content = []
        else:
            content.append(paragraph)
    add_section()
    return pieces
