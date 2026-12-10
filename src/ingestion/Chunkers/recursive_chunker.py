def chunk_recursive(text, target=500, max_size=800):
    """Split at paragraph, line, sentence, and word boundaries."""
    if target <= 0 or max_size < target:
        raise ValueError("Chunk sizes must satisfy 0 < target <= max_size.")
    separators = ["\n\n", "\n", ". ", " "]
    chunks = []
    def _split(text, sep_idx=0):
        if len(text) <= target:
            if text.strip():
                chunks.append(text.strip())
            return
        sep = separators[min(sep_idx, len(separators) - 1)]
        parts = text.split(sep)
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) > target and current:
                # Flush current — but enforce max_size
                if len(current) > max_size and sep_idx < len(separators) - 1:
                    _split(current, sep_idx + 1)
                elif len(current) > max_size:
                    # Last-resort hard split at max_size
                    _hard_split(current)
                else:
                    chunks.append(current.strip())
                current = part
            else:
                current = candidate
        if current.strip():
            if len(current) > max_size and sep_idx < len(separators) - 1:
                _split(current, sep_idx + 1)
            elif len(current) > max_size:
                _hard_split(current)
            else:
                chunks.append(current.strip())
    def _hard_split(text):
        """Last resort: split at max_size boundary. Guarantees the size limit."""
        for start in range(0, len(text), max_size):
            piece = text[start:start + max_size].strip()
            if piece:
                chunks.append(piece)
    _split(text)
    return chunks