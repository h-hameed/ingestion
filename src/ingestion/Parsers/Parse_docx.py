from docx import Document


def parse_docx(path):
    """Extract paragraphs and tables from a Word document."""
    document = Document(str(path))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    tables = ["\n".join(" | ".join(cell.text for cell in row.cells)
                        for row in table.rows) for table in document.tables]
    return "\n".join(paragraphs + tables)
