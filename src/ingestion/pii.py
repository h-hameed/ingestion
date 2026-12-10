import re

# These simple patterns are a starting point, not comprehensive PII detection.
PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)"),
}


def detect_pii(text):
    """Return types and spans only, so detected values are not logged."""
    return [{"type": kind, "start": match.start(), "end": match.end()}
            for kind, pattern in PATTERNS.items() for match in pattern.finditer(text)]


def redact_pii(text):
    """Replace overlapping PII spans without returning the original values."""
    spans = sorted(detect_pii(text), key=lambda item: (item["start"], -item["end"]))
    clean, position = [], 0
    for item in spans:
        if item["start"] < position:
            continue
        clean.extend([text[position:item["start"]], f"[{item['type']} REDACTED]"])
        position = item["end"]
    clean.append(text[position:])
    return "".join(clean)
